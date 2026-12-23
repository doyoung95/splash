#pragma once

// What a store of streamed routed experts reports (ExpertStore::stats,
// /status), apart from the store, whose header brings Metal and the MoE
// operators with it.

#include "model/LatencyHistogram.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace splash::model {

struct ExpertStoreStats final {
  // The store at its cap, at its floor and as it is, as ExpertStoreOptions
  // counts them (its staging and tables too), its chunks at the cap and
  // those live. The store as it is, the live chunks, their bytes and their
  // slots are zero while the store is released.
  uint64_t capBytes = 0;
  uint64_t floorBytes = 0;
  uint64_t liveBytes = 0;
  uint64_t capChunks = 0;
  uint64_t chunks = 0;
  uint64_t arenaBytes = 0; // the live chunks of every size
  uint64_t stagingBytes = 0;
  uint64_t slots = 0;    // the live chunks'
  uint64_t experts = 0;  // every block's routed experts
  uint64_t resident = 0; // slots holding an expert
  // Each streamed size's bytes a slot, one expert's planes; the store sizes
  // each at one share of its experts, its chunks' regions whole.
  std::vector<uint64_t> slotBytes;
  // The chunks given back while memory was short, and taken back after.
  uint64_t shrinks = 0;
  uint64_t regrows = 0;
  // The bytes releaseAboveFloor() would give back next and growTowardCap()
  // would take: zero at the floor and at the cap, while released and after
  // a failed load.
  uint64_t releaseUnitBytes = 0;
  uint64_t growUnitBytes = 0;
  // The bytes of every chunk above the floors, in the order
  // releaseAboveFloor() gives them back (the first is releaseUnitBytes).
  std::vector<uint64_t> releaseUnits;
  // Per use (uses[0] a prompt's loads, uses[1] a decode step's, whose steps
  // route their lanes' verify rows, ops::MoeBuffers::lanes): the
  // blocks loaded, the distinct experts they routed, those not resident and
  // of them those read ahead, the experts read ahead whole (routed or not),
  // the bytes read from the sources (ahead or not, routed or not), and the
  // round trips of the loads' host steps, one per round (metal::
  // HostStepTiming: the GPU's work before a step to the runner taking it up,
  // its work, its end to the GPU's work after it). Of a decode step's with
  // ExpertStoreOptions::residentBias, the routes that left the unbiased
  // top-k and the unbiased routing weights of the experts they left, in
  // 1 / MOE_RESIDENT_WEIGHT_ONE; with ExpertStoreOptions::expertKeep, the
  // routes it dropped (whose weights residentDisplaced then sums) and those
  // it kept past its keep for being resident. `idle` is each step's time the GPU ran none
  // of its command's dispatches (metal::HostStepTiming::idleSeconds).
  struct Use final {
    uint64_t loads = 0;
    uint64_t routed = 0;
    uint64_t read = 0;
    uint64_t prefetched = 0;
    uint64_t readAhead = 0;
    uint64_t readBytes = 0;
    uint64_t residentChanged = 0;
    uint64_t residentDisplaced = 0;
    uint64_t routesDropped = 0;
    uint64_t residentFree = 0;
    LatencyStats pickup, work, resume, idle;
  };
  Use uses[2];
  // The round trips, among uses[1]'s, of the decode loads' rounds that read
  // no expert: every expert their step routed was resident.
  LatencyStats idlePickup, idleWork, idleResume;
  // Why a load failed, which fails every later load too; empty while none
  // has.
  std::string failure;
};

} // namespace splash::model
