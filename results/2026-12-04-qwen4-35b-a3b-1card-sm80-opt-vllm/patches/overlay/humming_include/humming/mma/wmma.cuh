#pragma once

#include <humming/utils/all.cuh>


template <class Ctx, class ArithClass>
struct WMMA {
public:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using MmaShape = typename Ctx::MmaShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;
  using ElementB = typename Ctx::ElementB;
  using CRegistersType = typename MmaOpClass::CRegisters;
  using CRegistersArrayType = CRegistersType[WarpShape::M / MmaShape::M][WarpShape::N / MmaShape::N];

  static constexpr bool kHasZeroPoint = Ctx::kHasZeroPoint;
  static constexpr bool kIsFpZeroPoint = Ctx::kIsFpZeroPoint;
  static constexpr bool kUseFusedE8m0Scale = Ctx::kUseFusedE8m0Scale;
  static constexpr bool kNativeMixed = MmaOpClass::kNativeMixed;
  static constexpr bool kUseNativeDequant = Ctx::kUseNativeDequant && kUseNativeWeightDequant<ElementQB, ElementB>;
  // Prepacked NVFP4 (e2m1) -> BF16 path: only the indexed (MoE) kernels whose
  // weights went through the Inkling prepack; DSpark's dense NVFP4 linears keep
  // Humming's stock layout and dequant.
  static constexpr bool kInklingPrepackedFp4 = Ctx::kIsIndexedGemm && !kUseNativeDequant &&
      std::is_same<ElementB, BFloat16>::value && ElementQB::kBits == 4 &&
      ElementQB::kIsFloatingPointType && ElementQB::kExponentBits == 2 && !kHasZeroPoint;

  static constexpr uint32_t kPartMmaShapeK = 256 / ElementA::kBits;
  static constexpr uint32_t kNumWarpShapeNSplits = WarpShape::N == ElementA::kBits * 2 ? 2 : 1;

  Ctx &ctx;
  ArithClass &arith;
  typename MmaOpClass::ARegisters regs_a[2][WarpShape::M / MmaShape::M][kPartMmaShapeK / MmaShape::K];
  uint32_t regs_qb[2][ElementQB::kBits * (16 / ElementA::kBits)];
  typename MmaOpClass::BRegisters regs_b[2][WarpShape::N / MmaShape::N][kPartMmaShapeK / MmaShape::K];
  alignas(16) CRegistersArrayType regs_c[2];

  CUDA_INLINE
  WMMA(Ctx &ctx, ArithClass &arith)
      : ctx(ctx), arith(arith) {
  }

  CUDA_INLINE
  void zero_accum() {
    uint32_t *regs_c_ptr = regs_c_as_ptr(0);
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < sizeof(regs_c) / 4; i++) {
      regs_c_ptr[i] = 0;
    };
  };

  CUDA_INLINE
  void transform_b(uint32_t buffer_id, uint32_t iter_id) {
    if constexpr (Ctx::kUseLdmatrixDequant || (!kNativeMixed && std::is_same<ElementB, ElementQB>::value)) {
      return;
    } else if constexpr (kNativeMixed) {
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < WarpShape::N / 16; i++) {
        uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id][i * 16 / MmaShape::N]);
        repack_native_mxf8f6f4<ElementQB>(regs_qb[buffer_id], regs_b_ptr, i);
      }
    } else if constexpr (kUseFusedE8m0Scale) {
      uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id]);
      fused_dequant_for_mxfp4<ElementB, WarpShape::N / 16, false>(regs_qb[buffer_id], regs_b_ptr, arith.bs[buffer_id]);
    } else {
      if constexpr (ElementQB::kBits == 1 && kNumWarpShapeNSplits == 2) {
        regs_qb[buffer_id][0] = regs_qb[buffer_id][0] >> (ctx.warp_id() % 2 * (ElementA::kBits / 2));
      }

      PRAGMA_UNROLL
      for (uint32_t i = 0; i < WarpShape::N / 16; i++) {
        uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id][i * 16 / MmaShape::N]);
        uint4 zp_vals = arith.prepare_zp_for_dequant(buffer_id, i);
        uint32_t *zp_vals_ptr = reinterpret_cast<uint32_t *>(&zp_vals);
        if constexpr (kInklingPrepackedFp4) {
          // Inkling SM80 indexed (MoE) NVFP4 kernels: the weights were re-laid out at
          // load (`_nvfp4_prepack_words` in nvidia/ops/moe_sm90.py) so that each of
          // the four bf16x2 outputs of this 32-bit word is one shift + mask:
          //   per 16-bit half, slot j holds (s,e2,e1,m) of nibble j (+4 for the high
          //   half) at bit positions  j=0: {15,8,7,6}  j=1: {12,5,4,3}  j=2: {9,2,1,0}
          //   j=3: s@14, e2@11, e1@10, m@13.  Same bf16 bits as Humming's fp_to_fp.
          const uint32_t v = regs_qb[buffer_id][i];
          uint32_t *r = regs_b_ptr;
          r[0] = v & 0x81C081C0u;
          r[1] = (v << 3) & 0x81C081C0u;
          r[2] = (v << 6) & 0x81C081C0u;
          r[3] = ((v << 1) & 0x80008000u) | ((v >> 3) & 0x01800180u) | ((v >> 7) & 0x00400040u);
        } else if constexpr (kUseNativeDequant) {
          dequant_native<ElementQB, ElementB>(regs_qb[buffer_id], regs_b_ptr, i);
        } else {
          dequant<ElementQB, ElementB, kHasZeroPoint, kIsFpZeroPoint, kNumWarpShapeNSplits>(regs_qb[buffer_id], regs_b_ptr, i, zp_vals_ptr);
        }
        arith.may_apply_bs_and_zp_on_b(regs_b_ptr, i, buffer_id);
      };
    }
  };

  CUDA_INLINE
  void run(uint32_t stage_id, uint32_t iter_id) {
    uint32_t buffer_id = iter_id % 2;
    PRAGMA_UNROLL
    for (uint32_t k = 0; k < kPartMmaShapeK / MmaShape::K; k++) {
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < WarpShape::N / MmaShape::N; j++) {
        PRAGMA_UNROLL
        for (uint32_t m = 0; m < WarpShape::M / MmaShape::M; m++) {
          if constexpr (ElementA::kBits == 16 && MmaShape::M == 8 && MmaShape::N == 16 && MmaShape::K == 8 && !USE_PPU) {
            uint32_t *weight_values = reinterpret_cast<uint32_t *>(regs_b[buffer_id][j]);
            uint32_t transposed_b[2] = {weight_values[k], weight_values[k + 2]};
            MmaOpClass::fma(regs_a[buffer_id][m][k], transposed_b, regs_c[0][m][j], regs_c[0][m][j]);
          } else {
            MmaOpClass::fma(regs_a[buffer_id][m][k], regs_b[buffer_id][j][k], regs_c[0][m][j], regs_c[0][m][j]);
          }
          arith.may_apply_as_and_bs_on_mma_c(regs_c_as_ptr(), m, j, k, iter_id);
        }
      }
    }
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_a_as_ptr(uint32_t buffer_id) {
    return reinterpret_cast<T *>(regs_a[buffer_id]);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_qb_as_ptr(uint32_t buffer_id) {
    if constexpr (Ctx::kUseLdmatrixDequant || (!kNativeMixed && std::is_same<ElementB, ElementQB>::value)) {
      return reinterpret_cast<T *>(regs_b[buffer_id]);
    } else {
      return reinterpret_cast<T *>(regs_qb[buffer_id]);
    };
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_b_as_ptr() {
    return reinterpret_cast<T *>(regs_b);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_c_as_ptr(uint32_t buffer_id = 0) {
    return reinterpret_cast<T *>(regs_c[buffer_id]);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *final_regs_c_as_ptr() {
    if constexpr (ElementA::kBits == 16 && MmaShape::M == 8 && MmaShape::N == 16 && !USE_PPU) {
      // Restore the logical 8x16 accumulator layout before the epilogue.
      uint32_t lane = ctx.lane_id();
      uint32_t source_lane = (lane % 4) * 8 + lane / 8;
      bool is_odd_row = (lane / 4) % 2;
      PRAGMA_UNROLL
      for (uint32_t m = 0; m < WarpShape::M / MmaShape::M; m++) {
        PRAGMA_UNROLL
        for (uint32_t n = 0; n < WarpShape::N / MmaShape::N; n++) {
          auto &values = regs_c[0][m][n];
          PRAGMA_UNROLL
          for (uint32_t column = 0; column < 2; column++) {
            if constexpr (sizeof(typename MmaOpClass::ValTypeC) == 4) {
              float even_first = __shfl_sync(0xffffffff, values[column * 2], source_lane);
              float odd_first = __shfl_sync(0xffffffff, values[column * 2 + 1], source_lane);
              float even_second = __shfl_sync(0xffffffff, values[column * 2], source_lane + 4);
              float odd_second = __shfl_sync(0xffffffff, values[column * 2 + 1], source_lane + 4);
              values[column * 2] = is_odd_row ? odd_first : even_first;
              values[column * 2 + 1] = is_odd_row ? odd_second : even_second;
            } else {
              uint32_t first = __shfl_sync(0xffffffff, values[column], source_lane);
              uint32_t second = __shfl_sync(0xffffffff, values[column], source_lane + 4);
              values[column] = __byte_perm(first, second, is_odd_row ? 0x7632 : 0x5410);
            }
          }
        }
      }
    }
    return regs_c_as_ptr<T>(final_regs_c_index());
  };

  static constexpr uint32_t final_regs_c_index() {
    uint32_t index = 0;
    constexpr bool kIsGroupInputScale = Ctx::kInputScaleGroupSize > 0;
    constexpr bool kIsGroupWeightScale = Ctx::kIsGroupWeightScale;
    constexpr bool kIsBlockWeightScale = Ctx::kIsBlockWeightScale;

    if constexpr (ElementA::kBits < 16 && kIsGroupInputScale) {
      index = 1;
    }

    if constexpr (ElementA::kBits < 16 && !kUseFusedE8m0Scale && (kIsGroupWeightScale || kIsBlockWeightScale)) {
      index = 1;
    }

    return index;
  }
};
