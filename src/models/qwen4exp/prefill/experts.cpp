#include <algorithm>
#include <chrono>
#include <string>
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"

namespace basalt::prefill {
using namespace detail;

static double g_mp[6] = {};
static int64_t g_mps = 0;
static int g_mpn = 0;
static double g_att[41] = {}, g_first = 0;
static std::chrono::steady_clock::time_point g_mpt;
bool MainProf::on() {
    static const bool v = core::exp_flag("main_prof", 0) != 0;
    return v;
}
void MainProf::lap(int i) {
    const auto t = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t - g_mpt).count();
    if (i == 0) g_att[g_mpn] = ms;
    if (i == 0 && g_mpn == 0) g_first = ms;
    else g_mp[i] += ms;
    g_mpt = t;
}
void MainProf::layer(int64_t T, int64_t streamed) {
    g_mps += streamed;
    if (++g_mpn < 40) return;
    basalt::log::info("basalt prof", "main card, 40 layers of %lld tokens: attention+router %.0f ms, grouping on the host %.0f, launch %.0f, own experts still running %.0f, peer still running %.0f, combine %.0f; %lld experts staged",
                      (long long) T, g_mp[0], g_mp[1], g_mp[2], g_mp[3], g_mp[4], g_mp[5], (long long) g_mps);
    std::string a;
    for (int i = 0; i < 40; ++i) a += " " + std::to_string((int) g_att[i]);
    basalt::log::info("basalt prof", "attention+router by layer (the first one since the last chunk's end):%s", a.c_str());
    for (double& v : g_mp) v = 0;
    g_mps = 0;
    g_mpn = 0;
}

bool Prefill::Run::Chunk::Experts::execute() {
    if (fused_l) {
        if (!fused()) return false;
    } else if (fp4_fused_l) {
        if (!fp4_fused()) return false;
    } else if (mx8_flat_l) {
        if (!mx8_flat()) return false;
    } else {
        Group group(*this);
        if (!group.execute()) {
            if (cpu_fut.valid()) (void) cpu_fut.get();
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            return false;
        }
    }
    return finish();
}

bool Prefill::Run::Chunk::Experts::Group::execute() {
    if (!group()) return false;
    if (!cpu_start()) return false;
    if (!prepare_products()) return false;
    if (!peer_experts()) return false;   // enqueue the peer's share before the primary's own experts
    if (!start_staging()) return false;
    if (MainProf::on()) MainProf::lap(1);
    if (!walk()) return false;
    if (MainProf::on()) {
        MainProf::lap(2);
        cudaStreamSynchronize(m.cs);
        MainProf::lap(3);
        MainProf::layer(T, (int64_t) std::count_if(stage_of.begin(), stage_of.end(), [](int v) { return v >= 0; }));
    }
    return true;
}

// one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
// expert) is released once the blob is read
bool Prefill::Run::Chunk::Experts::Group::compute(size_t j, const uint8_t* blob_dev, int slot) {
    core::progress_beat();   // a layer is its experts: one landing is progress, so a drive-bound layer is not a stall
    if (blob_dev == nullptr && slot < 0) {   // a resolved expert with no place: the streamed walk refuses with these words
        err = "prefill: an expert is neither resident, streamed nor on the peer";
        return false;
    }
    if (mx8_l) return compute_mx8(j, blob_dev, slot);
    if (fp4_l) return compute_fp4(j, blob_dev, slot);
    if (use_mmq) return compute_mmq(j, blob_dev, slot);
    return compute_fp16(j, blob_dev, slot);
}

}  // namespace basalt::prefill
