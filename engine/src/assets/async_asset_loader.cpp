#include <mosaic/assets/async_asset_loader.hpp>
#include <mosaic/base/hash.hpp>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <utility>

#include <mosaic/core/jobsystem.hpp>
#if defined(MOSAIC_HAS_FILE_WATCHER)
#include <mosaic/platform/file_watcher.hpp>
#endif

namespace mosaic::assets {

namespace {

constexpr std::size_t kPriorityCount = 3u;
constexpr std::size_t kMaxRetainedFinishedRecords = 1024u;
constexpr std::size_t kMaxPendingReloads = 4096u;

constexpr std::size_t PriorityIndex(LoadPriority priority) noexcept {
  const std::size_t idx = static_cast<std::size_t>(priority);
  return idx < kPriorityCount ? idx : static_cast<std::size_t>(LoadPriority::Normal);
}

std::string NormalizeRelativePath(std::string path) {
  std::replace(path.begin(), path.end(), '\\', '/');
  return path;
}

struct DedupKey {
  std::string virtual_path;
  TypeId type_tag = 0u;

  bool operator==(const DedupKey &other) const noexcept {
    return type_tag == other.type_tag && virtual_path == other.virtual_path;
  }
};

struct DedupKeyHash {
  [[nodiscard]] std::size_t operator()(const DedupKey &key) const noexcept {
    const std::size_t h1 = std::hash<std::string>{}(key.virtual_path);
    const std::size_t h2 = std::hash<TypeId>{}(key.type_tag);
    return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6u) + (h1 >> 2u));
  }
};

enum class JobState : u8 {
  Pending = 0u,
  Loading = 1u,
  Ready = 2u,
  Done = 3u,
};

struct RequestListener {
  AsyncRequestId id = kInvalidAsyncRequest;
  AsyncAssetLoader::ErasedCompleteFn on_complete;
  bool cancelled = false;
};

struct LoadJob {
  std::string virtual_path;
  TypeId type_tag = 0u;
  LoadPriority priority = LoadPriority::Normal;
  bool deduplicated = false;
  JobState state = JobState::Pending;
  bool all_cancelled = false;
  AsyncAssetLoader::ErasedLoaderFn loader_fn;
  std::vector<RequestListener> listeners;
  Result<AsyncAssetLoader::ErasedPayload> result =
      std::unexpected(Error{ErrorCategory::Unknown, "Uninitialized result"});
};

struct RequestRecord {
  std::weak_ptr<LoadJob> job;
  LoadStatus status = LoadStatus::Pending;
  bool committed = false;
};

struct ReloadListenerEntry {
  u64 id = 0u;
  std::function<void(std::string_view)> callback;
};

} /* namespace */

struct AsyncAssetLoader::Impl {
  std::mutex lifecycle;
  mutable std::mutex mutex;
  std::condition_variable submitters_cv;
  jobsystem::Counter jobs;
  AsyncLoaderLimits limits;
  u32 max_concurrency = 0u;
  u32 pumps = 0u;                /* jobs submitted and not yet retired */
  u32 loading = 0u;              /* loader functions currently running */
  u32 in_flight_submitters = 0u; /* callers between ReservePumpsLocked and SubmitPumps completion */
  u32 outstanding = 0u;
  u64 rejected = 0u;
  bool initialized = false;
  bool stopping = false;

  AsyncRequestId next_request_id = 1u;
  std::deque<std::shared_ptr<LoadJob>> pending_queues[kPriorityCount];
  std::deque<std::shared_ptr<LoadJob>> ready_queue;
  std::unordered_map<DedupKey, std::shared_ptr<LoadJob>, DedupKeyHash> in_flight_by_key;
  std::unordered_map<AsyncRequestId, RequestRecord> records;
  std::deque<AsyncRequestId> finished_order;

  u64 submitted = 0u;
  u64 completed = 0u;
  u64 failed = 0u;
  u64 cancelled = 0u;
  u32 in_flight = 0u;

  std::mutex reload_mutex;
#if defined(MOSAIC_HAS_FILE_WATCHER)
  std::unique_ptr<platform::FileWatcher> watcher;
#endif
  f32 debounce_seconds = 0.15f;
  base::StringMap<f32> pending_reloads;
  std::vector<ReloadListenerEntry> reload_listeners;
  u64 next_listener_id = 1u;

  /* Past the cap the individual names collapse into "*" (rescan everything). */
  void QueueReloadLocked(std::string path) {
    if (pending_reloads.size() >= kMaxPendingReloads && !pending_reloads.contains(path)) {
      pending_reloads.clear();
      path = "*";
    }
    pending_reloads[std::move(path)] = debounce_seconds;
  }

  [[nodiscard]] std::size_t PendingCountLocked() const noexcept {
    std::size_t count = 0u;
    for (std::size_t i = 0u; i < kPriorityCount; ++i) {
      count += pending_queues[i].size();
    }
    return count;
  }

  /* Pumps to submit after the lock is released. */
  [[nodiscard]] u32 ReservePumpsLocked() noexcept {
    const std::size_t held = ready_queue.size() + loading;
    if (!initialized || stopping || pumps >= max_concurrency || held >= limits.max_ready) {
      return 0u;
    }
    const auto count = static_cast<u32>(std::min<std::size_t>(
        {max_concurrency - pumps, PendingCountLocked(), limits.max_ready - held}));
    if (count > 0u) {
      pumps += count;
      ++in_flight_submitters;
    }
    return count;
  }

  /* Must run unlocked: without job system workers a submission executes inline. */
  void SubmitPumps(u32 count) {
    if (count == 0u) {
      return;
    }
    for (u32 i = 0u; i < count; ++i) {
      jobs.Submit([this](const jobsystem::JobArgs &) { Pump(); }, jobsystem::Priority::Background);
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (in_flight_submitters > 0u && --in_flight_submitters == 0u) {
      submitters_cv.notify_all();
    }
  }

  std::shared_ptr<LoadJob> PopHighestPriorityLocked() {
    for (std::size_t i = 0u; i < kPriorityCount; ++i) {
      if (!pending_queues[i].empty()) {
        std::shared_ptr<LoadJob> job = std::move(pending_queues[i].front());
        pending_queues[i].pop_front();
        return job;
      }
    }
    return nullptr;
  }

  void EraseInFlightKeyLocked(const LoadJob &job) {
    if (!job.deduplicated) {
      return;
    }
    const DedupKey key{job.virtual_path, job.type_tag};
    const auto it = in_flight_by_key.find(key);
    if (it != in_flight_by_key.end() && it->second.get() == &job) {
      in_flight_by_key.erase(it);
    }
  }

  void UpdatePriorityLocked(const std::shared_ptr<LoadJob> &job, LoadPriority priority) {
    if (job->state != JobState::Pending ||
        PriorityIndex(priority) >= PriorityIndex(job->priority)) {
      return;
    }
    auto &old_queue = pending_queues[PriorityIndex(job->priority)];
    const auto it = std::find(old_queue.begin(), old_queue.end(), job);
    if (it != old_queue.end()) {
      old_queue.erase(it);
      job->priority = priority;
      pending_queues[PriorityIndex(priority)].push_back(job);
    }
  }

  /* Drops a job nobody listens to any more from whichever queue holds it. */
  void DiscardLocked(const std::shared_ptr<LoadJob> &job) {
    job->all_cancelled = true;
    EraseInFlightKeyLocked(*job);
    if (job->state == JobState::Pending) {
      auto &queue = pending_queues[PriorityIndex(job->priority)];
      std::erase(queue, job);
      job->state = JobState::Done;
      if (in_flight > 0u) {
        --in_flight;
      }
    } else if (job->state == JobState::Ready) {
      std::erase(ready_queue, job);
      job->state = JobState::Done;
    }
  }

  /* Retain at most kMaxRetainedFinishedRecords terminal (Completed/Failed/
     Cancelled) request records so long-running sessions never leak RAM. */
  void RecordFinishedLocked(AsyncRequestId id) {
    finished_order.push_back(id);
    while (finished_order.size() > kMaxRetainedFinishedRecords) {
      const AsyncRequestId oldest = finished_order.front();
      finished_order.pop_front();
      records.erase(oldest);
    }
  }

  /* Marks one listener of a finished job as delivered and hands out its callback, so that a
     callback can still cancel the ones after it, or shut the loader down. Returns false when
     there is none left. */
  [[nodiscard]] bool CommitNext(LoadJob &job, AsyncAssetLoader::ErasedCompleteFn &callback,
                                bool &is_last) {
    const std::lock_guard<std::mutex> lock(mutex);
    for (std::size_t i = 0u; i < job.listeners.size(); ++i) {
      RequestListener &listener = job.listeners[i];
      if (listener.cancelled) {
        continue;
      }
      const auto rec_it = records.find(listener.id);
      if (rec_it == records.end() || rec_it->second.status == LoadStatus::Cancelled) {
        continue;
      }
      if (rec_it->second.committed) {
        continue;
      }
      rec_it->second.committed = true;
      --outstanding;
      ++(job.result.has_value() ? completed : failed);
      RecordFinishedLocked(listener.id);
      callback = std::move(listener.on_complete);
      is_last = std::all_of(job.listeners.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                            job.listeners.end(),
                            [](const RequestListener &later) { return later.cancelled; });
      return true;
    }
    return false;
  }

  /* Loads pending requests until none is left or the ready queue is full. */
  void Pump() {
    for (;;) {
      std::shared_ptr<LoadJob> job;
      AsyncAssetLoader::ErasedLoaderFn loader_fn;
      std::string virtual_path;

      {
        std::lock_guard<std::mutex> lock(mutex);
        if (!stopping && ready_queue.size() + loading < limits.max_ready) {
          job = PopHighestPriorityLocked();
        }
        if (!job) {
          --pumps;
          return;
        }
        ++loading;

        job->state = JobState::Loading;
        for (const RequestListener &listener : job->listeners) {
          if (!listener.cancelled) {
            const auto rec_it = records.find(listener.id);
            if (rec_it != records.end() && rec_it->second.status == LoadStatus::Pending) {
              rec_it->second.status = LoadStatus::Loading;
            }
          }
        }
        loader_fn = job->loader_fn;
        virtual_path = job->virtual_path;
      }

      Result<AsyncAssetLoader::ErasedPayload> loaded =
          loader_fn ? loader_fn(virtual_path)
                    : Result<AsyncAssetLoader::ErasedPayload>(std::unexpected(
                          Error{ErrorCategory::InvalidArgument, "Null async asset loader"}));

      {
        std::lock_guard<std::mutex> lock(mutex);
        --loading;
        EraseInFlightKeyLocked(*job);
        if (in_flight > 0u) {
          --in_flight;
        }

        if (stopping || job->all_cancelled) {
          job->state = JobState::Done;
          continue;
        }

        job->result = std::move(loaded);
        const LoadStatus finished_status =
            job->result.has_value() ? LoadStatus::Ready : LoadStatus::Failed;

        bool any_active = false;
        for (const RequestListener &listener : job->listeners) {
          if (!listener.cancelled) {
            any_active = true;
            const auto rec_it = records.find(listener.id);
            if (rec_it != records.end() && rec_it->second.status != LoadStatus::Cancelled) {
              rec_it->second.status = finished_status;
            }
          }
        }

        if (any_active) {
          job->state = JobState::Ready;
          ready_queue.push_back(std::move(job));
        } else {
          job->state = JobState::Done;
        }
      }
    }
  }
};

AsyncAssetLoader::AsyncAssetLoader(AsyncLoaderLimits limits) : impl_(std::make_unique<Impl>()) {
  impl_->limits.max_outstanding = std::max(limits.max_outstanding, 1u);
  impl_->limits.max_ready = std::max(limits.max_ready, 1u);
}

AsyncAssetLoader::~AsyncAssetLoader() { Shutdown(); }

void AsyncAssetLoader::Initialize(u32 max_concurrency) {
  u32 pumps = 0u;
  {
    std::lock_guard guard(impl_->lifecycle);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->initialized) {
      return;
    }
    impl_->max_concurrency = std::max(max_concurrency, 1u);
    impl_->stopping = false;
    impl_->initialized = true;
    pumps = impl_->ReservePumpsLocked();
  }
  impl_->SubmitPumps(pumps);
}

void AsyncAssetLoader::Shutdown() {
  std::lock_guard guard(impl_->lifecycle);
  std::deque<std::shared_ptr<LoadJob>> discarded_pending[kPriorityCount];
  std::unordered_map<DedupKey, std::shared_ptr<LoadJob>, DedupKeyHash> discarded_in_flight;
  {
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->stopping = true;
    impl_->initialized = false;
    /* Account for queued, executing and completed-but-unpolled jobs, including
       move-only requests that are absent from the deduplication table. */
    std::vector<AsyncRequestId> cancelled;
    for (auto &[id, record] : impl_->records) {
      if (record.committed || record.status == LoadStatus::Cancelled)
        continue;
      record.status = LoadStatus::Cancelled;
      ++impl_->cancelled;
      cancelled.push_back(id);
    }
    for (auto id : cancelled)
      impl_->RecordFinishedLocked(id);
    for (std::size_t i = 0u; i < kPriorityCount; ++i) {
      discarded_pending[i].swap(impl_->pending_queues[i]);
    }
    discarded_in_flight.swap(impl_->in_flight_by_key);
    /* Wait for any caller between ReservePumpsLocked() and SubmitPumps() to
       finish posting its jobs before draining the counter. */
    impl_->submitters_cv.wait(lock, [this]() { return impl_->in_flight_submitters == 0u; });
  }
  for (std::size_t i = 0u; i < kPriorityCount; ++i) {
    discarded_pending[i].clear();
  }
  discarded_in_flight.clear();

  impl_->jobs.Wait();

  std::deque<std::shared_ptr<LoadJob>> discarded_ready;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    discarded_ready.swap(impl_->ready_queue);
    impl_->in_flight = 0u;
    impl_->outstanding = 0u;
  }
  discarded_ready.clear();

  StopWatching();
}

AsyncRequestId AsyncAssetLoader::RequestBytes(
    std::string virtual_path, std::function<Result<std::vector<u8>>(std::string_view)> loader_fn,
    std::function<void(std::string_view, Result<std::vector<u8>>)> on_complete,
    LoadPriority priority) {
  return RequestTyped<std::vector<u8>>(std::move(virtual_path), std::move(loader_fn),
                                       std::move(on_complete), priority);
}

AsyncRequestId AsyncAssetLoader::RequestErased(std::string virtual_path, TypeId type_tag,
                                               ErasedLoaderFn loader_fn,
                                               ErasedCompleteFn on_complete, LoadPriority priority,
                                               bool allow_dedup) {
  if (!loader_fn) {
    return kInvalidAsyncRequest;
  }

  std::unique_lock<std::mutex> lock(impl_->mutex);
  if (impl_->stopping) {
    return kInvalidAsyncRequest;
  }
  if (impl_->outstanding >= impl_->limits.max_outstanding) {
    ++impl_->rejected;
    return kInvalidAsyncRequest;
  }
  ++impl_->outstanding;
  const AsyncRequestId id = impl_->next_request_id++;
  ++impl_->submitted;

  if (allow_dedup) {
    const DedupKey key{virtual_path, type_tag};
    const auto it = impl_->in_flight_by_key.find(key);
    if (it != impl_->in_flight_by_key.end()) {
      std::shared_ptr<LoadJob> existing = it->second;
      if (existing && !existing->all_cancelled &&
          (existing->state == JobState::Pending || existing->state == JobState::Loading)) {
        existing->listeners.push_back(RequestListener{id, std::move(on_complete), false});

        const LoadStatus initial_status =
            existing->state == JobState::Loading ? LoadStatus::Loading : LoadStatus::Pending;
        impl_->records[id] = RequestRecord{existing, initial_status, false};

        impl_->UpdatePriorityLocked(existing, priority);
        return id;
      }
    }
  }

  auto job = std::make_shared<LoadJob>();
  job->virtual_path = std::move(virtual_path);
  job->type_tag = type_tag;
  job->priority = priority;
  job->deduplicated = allow_dedup;
  job->state = JobState::Pending;
  job->loader_fn = std::move(loader_fn);
  job->listeners.push_back(RequestListener{id, std::move(on_complete), false});

  impl_->records[id] = RequestRecord{job, LoadStatus::Pending, false};
  if (allow_dedup) {
    impl_->in_flight_by_key[DedupKey{job->virtual_path, type_tag}] = job;
  }
  impl_->pending_queues[PriorityIndex(priority)].push_back(std::move(job));
  ++impl_->in_flight;

  const u32 pumps = impl_->ReservePumpsLocked();
  lock.unlock();
  impl_->SubmitPumps(pumps);
  return id;
}

bool AsyncAssetLoader::Cancel(AsyncRequestId id) {
  if (id == kInvalidAsyncRequest) {
    return false;
  }

  /* Hold cancelled callback and job reference outside the mutex so destroying
     user captures can never deadlock if a destructor re-enters the loader. */
  ErasedCompleteFn discarded_callback;
  std::shared_ptr<LoadJob> job;
  u32 pumps = 0u;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto rec_it = impl_->records.find(id);
    if (rec_it == impl_->records.end()) {
      return false;
    }
    RequestRecord &record = rec_it->second;
    if (record.committed || record.status == LoadStatus::Cancelled) {
      return false;
    }

    record.status = LoadStatus::Cancelled;
    ++impl_->cancelled;
    --impl_->outstanding;
    job = record.job.lock();
    impl_->RecordFinishedLocked(id);

    if (job) {
      bool any_remaining = false;
      for (RequestListener &listener : job->listeners) {
        if (listener.id == id) {
          listener.cancelled = true;
          discarded_callback = std::move(listener.on_complete);
          listener.on_complete = {};
        } else if (!listener.cancelled) {
          any_remaining = true;
        }
      }
      if (!any_remaining) {
        impl_->DiscardLocked(job);
        pumps = impl_->ReservePumpsLocked();
      }
    }
  }

  impl_->SubmitPumps(pumps);
  return true;
}

LoadStatus AsyncAssetLoader::Status(AsyncRequestId id) const {
  if (id == kInvalidAsyncRequest) {
    return LoadStatus::Failed;
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto rec_it = impl_->records.find(id);
  if (rec_it == impl_->records.end()) {
    return LoadStatus::Failed;
  }
  return rec_it->second.status;
}

u32 AsyncAssetLoader::PollCompletions(u32 max_completions) {
  if (max_completions == 0u) {
    return 0u;
  }

  std::vector<std::shared_ptr<LoadJob>> batch;
  u32 pumps = 0u;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    while (batch.size() < static_cast<std::size_t>(max_completions) &&
           !impl_->ready_queue.empty()) {
      batch.push_back(std::move(impl_->ready_queue.front()));
      impl_->ready_queue.pop_front();
      batch.back()->state = JobState::Done;
    }
    pumps = impl_->ReservePumpsLocked();
  }
  impl_->SubmitPumps(pumps);

  u32 delivered = 0u;
  for (const std::shared_ptr<LoadJob> &job : batch) {
    ErasedCompleteFn callback;
    bool is_last = false;
    bool any = false;
    while (impl_->CommitNext(*job, callback, is_last)) {
      any = true;
      if (callback) {
        callback(job->virtual_path, job->result, is_last);
        callback = {};
      }
    }
    delivered += any ? 1u : 0u;
  }
  return delivered;
}

AsyncLoaderStats AsyncAssetLoader::Stats() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  AsyncLoaderStats out{};
  out.submitted = impl_->submitted;
  out.completed = impl_->completed;
  out.failed = impl_->failed;
  out.cancelled = impl_->cancelled;
  out.in_flight = impl_->in_flight;
  out.ready_queue = static_cast<u32>(impl_->ready_queue.size());
  out.rejected = impl_->rejected;
  return out;
}

VoidResult AsyncAssetLoader::WatchDirectory(PathArg dir, f32 debounce_seconds) {
  if (!std::isfinite(debounce_seconds) || debounce_seconds < 0.0f) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "debounce_seconds must be finite and non-negative"});
  }

#if defined(MOSAIC_HAS_FILE_WATCHER)
  std::lock_guard guard(impl_->lifecycle);
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->stopping) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Cannot watch directory after Shutdown()"});
    }
  }
  StopWatching();

  {
    std::lock_guard lock(impl_->reload_mutex);
    impl_->debounce_seconds = debounce_seconds;
  }
  Impl *impl_ptr = impl_.get();
  auto watcher = platform::FileWatcher::Create(
      dir,
      [impl_ptr](std::vector<std::string> changed_names) {
        std::lock_guard<std::mutex> lock(impl_ptr->reload_mutex);
        for (std::string &name : changed_names) {
          impl_ptr->QueueReloadLocked(NormalizeRelativePath(std::move(name)));
        }
      },
      true);

  if (!watcher) {
    return std::unexpected(Error{ErrorCategory::FileNotFound,
                                 "Failed to watch directory: " + std::string(dir.Utf8())});
  }

  /* Destroying a watcher joins its thread, whose callback takes reload_mutex:
     a replaced watcher must die after the lock is released. */
  std::unique_ptr<platform::FileWatcher> previous;
  {
    std::lock_guard<std::mutex> lock(impl_->reload_mutex);
    previous = std::exchange(impl_->watcher, std::move(watcher));
  }
  return {};
#else
  (void)dir;
  return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                               "Directory watching is disabled (MOSAIC_ENABLE_FILE_WATCHER=OFF)"});
#endif
}

void AsyncAssetLoader::StopWatching() {
#if defined(MOSAIC_HAS_FILE_WATCHER)
  std::unique_ptr<platform::FileWatcher> local_watcher;
  {
    std::lock_guard<std::mutex> lock(impl_->reload_mutex);
    local_watcher = std::move(impl_->watcher);
  }
  local_watcher.reset();
#endif
  std::lock_guard<std::mutex> lock(impl_->reload_mutex);
  impl_->pending_reloads.clear();
}

u64 AsyncAssetLoader::AddReloadListener(
    std::function<void(std::string_view relative_path)> listener) {
  if (!listener) {
    return 0u;
  }
  std::lock_guard<std::mutex> lock(impl_->reload_mutex);
  const u64 id = impl_->next_listener_id++;
  impl_->reload_listeners.push_back(ReloadListenerEntry{id, std::move(listener)});
  return id;
}

void AsyncAssetLoader::RemoveReloadListener(u64 listener_id) {
  if (listener_id == 0u) {
    return;
  }
  std::vector<std::function<void(std::string_view)>> discarded;
  {
    std::lock_guard<std::mutex> lock(impl_->reload_mutex);
    auto &listeners = impl_->reload_listeners;
    for (auto it = listeners.begin(); it != listeners.end();) {
      if (it->id == listener_id) {
        discarded.push_back(std::move(it->callback));
        it = listeners.erase(it);
      } else {
        ++it;
      }
    }
  }
}

u32 AsyncAssetLoader::PollHotReloads(f32 dt_seconds) {
  const f32 step = (std::isfinite(dt_seconds) && dt_seconds > 0.0f) ? dt_seconds : 0.0f;
  std::vector<std::string> ready_paths;
  std::vector<ReloadListenerEntry> listeners_copy;

  {
    std::lock_guard<std::mutex> lock(impl_->reload_mutex);
    for (auto it = impl_->pending_reloads.begin(); it != impl_->pending_reloads.end();) {
      it->second -= step;
      if (it->second <= 0.0f) {
        ready_paths.push_back(it->first);
        it = impl_->pending_reloads.erase(it);
      } else {
        ++it;
      }
    }
    if (!ready_paths.empty()) {
      listeners_copy = impl_->reload_listeners;
    }
  }

  std::sort(ready_paths.begin(), ready_paths.end());
  for (const std::string &path : ready_paths) {
    for (const ReloadListenerEntry &listener : listeners_copy) {
      /* An earlier call may have removed it, along with whatever it refers to. */
      bool registered = false;
      {
        std::lock_guard<std::mutex> lock(impl_->reload_mutex);
        registered = std::ranges::find(impl_->reload_listeners, listener.id,
                                       &ReloadListenerEntry::id) != impl_->reload_listeners.end();
      }
      if (registered) {
        listener.callback(path);
      }
    }
  }

  return static_cast<u32>(ready_paths.size());
}

void AsyncAssetLoader::NotifyFileChangedForTest(std::string relative_path) {
  std::string normalized = NormalizeRelativePath(std::move(relative_path));
  std::lock_guard<std::mutex> lock(impl_->reload_mutex);
  impl_->QueueReloadLocked(std::move(normalized));
}

} /* namespace mosaic::assets */
