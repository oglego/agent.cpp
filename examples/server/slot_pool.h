#pragma once

// A pool of reusable slots (agent + KV cache) with prefix-affinity routing,
// a bounded wait queue and a wait timeout.
//
// Slot must expose `std::vector<common_chat_msg> history`: the conversation
// its KV cache was last built from. It is only a routing hint; correctness
// comes from Model comparing tokens.

#include "chat.h"
#include "openai_compat.h"
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

// Thrown when no slot becomes free in time. Maps to HTTP 503.
struct PoolBusy : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

template<typename Slot>
class SlotPool
{
  public:
    SlotPool(size_t max_waiting = 16,
             std::chrono::milliseconds timeout = std::chrono::seconds(60))
      : max_waiting_(max_waiting)
      , timeout_(timeout)
    {
    }

    // Not thread-safe: register every slot before serving requests.
    void add(std::unique_ptr<Slot> slot)
    {
        free_.push_back(slot.get());
        slots_.push_back(std::move(slot));
    }

    // Picks the free slot sharing the longest message prefix with `messages`.
    // Without any match it takes the longest-idle slot (front of free_), so a
    // warm slot is not evicted by an unrelated conversation.
    // @throws PoolBusy if the queue is full or the wait times out
    Slot* acquire(const std::vector<common_chat_msg>& messages)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (free_.empty()) {
            if (waiting_ >= max_waiting_) {
                throw PoolBusy("all slots busy and the wait queue is full");
            }
            ++waiting_;
            const bool ok =
              cv_.wait_for(lock, timeout_, [&] { return !free_.empty(); });
            --waiting_;
            if (!ok) {
                throw PoolBusy("timed out waiting for a free slot");
            }
        }
        auto best = free_.begin();
        size_t best_score = 0;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            size_t score = openai::shared_prefix((*it)->history, messages);
            if (score > best_score) {
                best = it;
                best_score = score;
            }
        }
        Slot* slot = *best;
        free_.erase(best);
        return slot;
    }

    void release(Slot* slot)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            free_.push_back(slot);
        }
        cv_.notify_one();
    }

  private:
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<Slot*> free_;
    size_t waiting_ = 0;
    size_t max_waiting_;
    std::chrono::milliseconds timeout_;
    std::mutex mutex_;
    std::condition_variable cv_;
};

// RAII hold on a slot; released on destruction, including on exceptions.
template<typename Slot>
struct PoolLease
{
    SlotPool<Slot>& pool;
    Slot* slot;
    PoolLease(SlotPool<Slot>& p, const std::vector<common_chat_msg>& messages)
      : pool(p)
      , slot(p.acquire(messages))
    {
    }
    ~PoolLease() { pool.release(slot); }
    PoolLease(const PoolLease&) = delete;
    PoolLease& operator=(const PoolLease&) = delete;
};
