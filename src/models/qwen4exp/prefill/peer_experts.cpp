#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/core/diag.hpp"
#include <algorithm>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::peer_experts() {
    peer_now = use_mmq && !order_peer.empty();
    if (!peer_now) return true;
    PeerPrefill& P = *ppc;
    const auto& f = lay.fmt[(size_t) l];
    std::vector<PeerShare::Expert> ex;
    PeerShare::Layer L;
    L.gu_type = mmq_gt;
    L.d_type = mmq_dt;
    L.up_type = mmq_ut;
    L.up_at = mmq_gb;
    // read in place out of the peer's slots where no product reads past a matrix (as the main card's `in_place`)
    const bool zero = P.reduce && core::exp_flag("peer_zero", 1) != 0 && lay.native && f.tail == 0 &&
                      MMQ_GROUP <= mmq::kGatherGroupMax && mmq::read_past_bytes(mmq_gt, N) == 0 &&
                      mmq::read_past_bytes(mmq_ut, N) == 0 && mmq::read_past_bytes(mmq_dt, FF) == 0;
    PeerShare::Reduce red;
    // groups of up to MMQ_GROUP experts and at most G rows, each one launch; in token blocks whose sums leave early
    const int64_t nblk = P.reduce ? std::max<int64_t>(1, std::min<int64_t>((int64_t) core::exp_flag("peer_blocks", 1), T / 512)) : 1;
    for (int64_t q = 0; q < nblk; ++q) {
        const int32_t t0 = (int32_t) (T * q / nblk), t1 = (int32_t) (T * (q + 1) / nblk);
        size_t in_group = 0;
        int64_t gr = 0;
        bool first = true;
        for (const int32_t e : order_peer) {
            const int32_t* r0 = src_h + m.off[(size_t) e];
            const int32_t* r1 = r0 + m.cnt[(size_t) e];
            const int32_t* a = std::lower_bound(r0, r1, t0);   // an expert's rows are in token order
            const int32_t* b = std::lower_bound(a, r1, t1);
            const int64_t c = b - a;
            if (c == 0) continue;
            PeerShare::Expert x;
            x.blob = P.peer->slot_ptr(l, e);
            x.on_peer = true;
            x.tok = a;
            x.pair = pair_h.data() + (a - src_h);
            x.n = (int) c;
            x.group = first || in_group == (size_t) MMQ_GROUP || gr + c > P.G;
            if (x.group) {
                in_group = 0;
                gr = 0;
            }
            first = false;
            ++in_group;
            gr += c;
            ex.push_back(x);
        }
        if (q + 1 < nblk) red.blocks.push_back({ex.size(), t1});
    }
    // a group's blobs out of the peer's slots into the MMQ layout of a group buffer (peer_down_at)
    const size_t gub = mmq_gub, gb = mmq_gb, ub = mmq_ub, db = mmq_db, down_at = peer_down_at(mmq_plan());
    const bool native = lay.native;
    const size_t up_off = f.up_off, down_off = f.down_off, tail = f.tail, bytes = f.bytes;
    L.gu_stride = gub;
    L.down_off = down_at;
    L.d_stride = db;
    L.stage = [=](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* grp, void* stream) {
        uint8_t* grp_d = grp + down_at;
        for (size_t q = 0; q < blobs.size(); ++q) {
            const uint8_t* bd = blobs[q].first;
            if (native)
                mmq::gather_native(bd, bd + up_off, gb, bd + down_off, db, grp + q * gub, grp_d + q * db, stream,
                                   tail ? bd + bytes - tail : nullptr, grp_scales(grp_d) + 4 * q, ub);
            else
                mmq::gather_q2(bd, grp + q * gub, grp_d + q * db, stream);
        }
        cudaMemsetAsync(grp + blobs.size() * gub, 0, MMQ_TAIL, (cudaStream_t) stream);
        cudaMemsetAsync(grp_d + blobs.size() * db, 0, MMQ_TAIL, (cudaStream_t) stream);
    };
    if (zero) {
        L.stage = nullptr;
        L.zero_copy = true;
        L.up_at = up_off;
        L.down_off = down_off;
    }
    L.act = [native, tail, down_at, form = experts.scale_form()](const float* gu, float* h, const PeerShare::Launch& lv, void* stream) {
        const float* sc = native && tail ? grp_scales((uint8_t*) lv.stage + down_at) + 4 * lv.q0 : nullptr;
        mmq::swiglu(gu, h, lv.rows, FF, !native, stream, sc, lv.bounds, lv.n, form);
    };
    // more rows than tokens: the peer sums its weighted rows and sends [T, N] once, into the block the rows had
    float* const dst = m.Dm + (size_t) rows_local * N;
    red.bf16 = core::exp_flag("peer_bf16", 1) != 0;
    red.w_main = m.w;
    red.w_count = T * K;
    red.acc_dst = dst;
    if (zero && P.share->has_sum()) {   // in token blocks: each block arrives, computes and leaves beside its neighbours
        std::vector<PeerShare::Expert> whole;
        for (const int32_t e : order_peer) {
            PeerShare::Expert x;
            x.blob = P.peer->slot_ptr(l, e);
            x.on_peer = true;
            x.tok = src_h + m.off[(size_t) e];
            x.pair = pair_h.data() + m.off[(size_t) e];
            x.n = (int) m.cnt[(size_t) e];
            whole.push_back(x);
        }
        if (rows_peer >= T) {   // the sum lies in the block the rows would have had
            if (!P.share->run_sum(L, m.mixed32(T, m.cs), (int) T, whole, m.w, dst, m.cs, err)) return false;
            experts.peer_acc = dst;
            experts.peer_lo = (int32_t) rows_local;
            experts.peer_hi = (int32_t) (rows_local + rows_peer);
            return true;
        }
    }
    const bool want = P.reduce;
    if (!P.share->run(L, m.mixed32(T, m.cs), (int) T, ex, dst, m.cs, err, want ? &red : nullptr)) return false;
    if (red.active) {
        experts.peer_acc = dst;
        experts.peer_lo = (int32_t) rows_local;
        experts.peer_hi = (int32_t) (rows_local + rows_peer);
    }
    return true;
}

}  // namespace basalt::prefill
