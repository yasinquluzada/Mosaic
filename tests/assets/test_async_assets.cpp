#include <doctest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <mosaic/assets/asset_cache.hpp>
#include <mosaic/assets/async_asset_loader.hpp>

namespace {

struct TestTextureTag {};

struct TestTexture {
  std::string path;
  u32 version = 0u;
};

template <typename Pred> bool WaitUntil(Pred &&pred, int timeout_ms = 3000) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return pred();
}

/* For conditions another thread is bound to reach: waits without a clock. */
template <typename Pred> void SpinUntil(Pred &&pred) {
  while (!pred()) {
    std::this_thread::yield();
  }
}

} /* namespace */

TEST_SUITE("AsyncAssetLoader") {

  TEST_CASE("Priority ordering runs Critical before Normal before Background "
            "and preserves FIFO within a priority level") {
    mosaic::assets::AsyncAssetLoader loader;
    std::mutex order_mutex;
    std::vector<std::string> execution_order;

    auto make_loader = [&](std::string label) {
      return [&, label = std::move(label)](std::string_view) -> mosaic::Result<std::vector<u8>> {
        {
          std::lock_guard<std::mutex> lock(order_mutex);
          execution_order.push_back(label);
        }
        return std::vector<u8>{1u, 2u, 3u};
      };
    };

    /* Queue items before starting the single worker thread so the priority
       queue ordering is completely deterministic. */
    const auto id_bg1 = loader.RequestBytes("bg/1.bin", make_loader("bg1"), nullptr,
                                            mosaic::assets::LoadPriority::Background);
    const auto id_norm1 = loader.RequestBytes("norm/1.bin", make_loader("norm1"), nullptr,
                                              mosaic::assets::LoadPriority::Normal);
    const auto id_crit1 = loader.RequestBytes("crit/1.bin", make_loader("crit1"), nullptr,
                                              mosaic::assets::LoadPriority::Critical);
    const auto id_bg2 = loader.RequestBytes("bg/2.bin", make_loader("bg2"), nullptr,
                                            mosaic::assets::LoadPriority::Background);
    const auto id_crit2 = loader.RequestBytes("crit/2.bin", make_loader("crit2"), nullptr,
                                              mosaic::assets::LoadPriority::Critical);
    const auto id_norm2 = loader.RequestBytes("norm/2.bin", make_loader("norm2"), nullptr,
                                              mosaic::assets::LoadPriority::Normal);

    CHECK(loader.Status(id_bg1) == mosaic::assets::LoadStatus::Pending);
    CHECK(loader.Status(id_crit1) == mosaic::assets::LoadStatus::Pending);
    CHECK(loader.Stats().in_flight == 6u);

    loader.Initialize(1u);

    REQUIRE(WaitUntil([&]() { return loader.Stats().ready_queue == 6u; }));
    CHECK(loader.PollCompletions(64u) == 6u);

    CHECK(loader.Status(id_crit1) == mosaic::assets::LoadStatus::Ready);
    CHECK(loader.Status(id_crit2) == mosaic::assets::LoadStatus::Ready);
    CHECK(loader.Status(id_norm1) == mosaic::assets::LoadStatus::Ready);
    CHECK(loader.Status(id_norm2) == mosaic::assets::LoadStatus::Ready);
    CHECK(loader.Status(id_bg1) == mosaic::assets::LoadStatus::Ready);
    CHECK(loader.Status(id_bg2) == mosaic::assets::LoadStatus::Ready);

    const std::vector<std::string> expected = {"crit1", "crit2", "norm1", "norm2", "bg1", "bg2"};
    {
      std::lock_guard<std::mutex> lock(order_mutex);
      CHECK(execution_order == expected);
    }

    loader.Shutdown();
  }

  TEST_CASE("PollCompletions respects max_completions frame budget and runs "
            "callbacks on the calling thread") {
    mosaic::assets::AsyncAssetLoader loader;
    loader.Initialize(2u);

    const std::thread::id main_tid = std::this_thread::get_id();
    u32 callback_count = 0u;
    bool all_on_main_thread = true;

    for (u32 i = 0u; i < 5u; ++i) {
      const std::string path = "meshes/item_" + std::to_string(i) + ".mesh";
      const auto req_id = loader.RequestTyped<TestTexture>(
          path,
          [i](std::string_view p) -> mosaic::Result<TestTexture> {
            return TestTexture{std::string(p), i + 10u};
          },
          [&](std::string_view, mosaic::Result<TestTexture> res) {
            if (std::this_thread::get_id() != main_tid) {
              all_on_main_thread = false;
            }
            REQUIRE(res.has_value());
            ++callback_count;
          });
      CHECK(req_id != mosaic::assets::kInvalidAsyncRequest);
    }

    REQUIRE(WaitUntil([&]() { return loader.Stats().ready_queue == 5u; }));

    CHECK(loader.PollCompletions(2u) == 2u);
    CHECK(callback_count == 2u);
    CHECK(loader.Stats().ready_queue == 3u);
    CHECK(loader.Stats().completed == 2u);

    CHECK(loader.PollCompletions(2u) == 2u);
    CHECK(callback_count == 4u);
    CHECK(loader.Stats().ready_queue == 1u);
    CHECK(loader.Stats().completed == 4u);

    CHECK(loader.PollCompletions(2u) == 1u);
    CHECK(callback_count == 5u);
    CHECK(loader.Stats().ready_queue == 0u);
    CHECK(loader.Stats().completed == 5u);
    CHECK(loader.PollCompletions(2u) == 0u);
    CHECK(all_on_main_thread);

    loader.Shutdown();
  }

  TEST_CASE("Cancel prevents pending execution and loader errors propagate "
            "with LoadStatus::Failed") {
    mosaic::assets::AsyncAssetLoader loader;

    std::atomic<u32> cancelled_loader_calls{0u};
    bool cancelled_cb_called = false;
    bool failed_cb_called = false;
    mosaic::ErrorCategory observed_error = mosaic::ErrorCategory::Unknown;

    const auto cancel_id = loader.RequestBytes(
        "audio/skip.ogg",
        [&](std::string_view) -> mosaic::Result<std::vector<u8>> {
          cancelled_loader_calls.fetch_add(1u);
          return std::vector<u8>{9u};
        },
        [&](std::string_view, mosaic::Result<std::vector<u8>>) { cancelled_cb_called = true; });

    const auto fail_id = loader.RequestBytes(
        "audio/missing.ogg",
        [](std::string_view) -> mosaic::Result<std::vector<u8>> {
          return std::unexpected(
              mosaic::Error{mosaic::ErrorCategory::FileNotFound, "missing file"});
        },
        [&](std::string_view, mosaic::Result<std::vector<u8>> res) {
          failed_cb_called = true;
          CHECK_FALSE(res.has_value());
          if (!res.has_value()) {
            observed_error = res.error().category;
          }
        });

    CHECK(loader.Cancel(cancel_id));
    CHECK_FALSE(loader.Cancel(cancel_id));
    CHECK(loader.Status(cancel_id) == mosaic::assets::LoadStatus::Cancelled);

    loader.Initialize(1u);

    REQUIRE(WaitUntil([&]() {
      const auto s = loader.Stats();
      return s.in_flight == 0u && s.ready_queue == 1u;
    }));

    CHECK(loader.PollCompletions(16u) == 1u);
    CHECK(cancelled_loader_calls.load() == 0u);
    CHECK_FALSE(cancelled_cb_called);
    CHECK(failed_cb_called);
    CHECK(observed_error == mosaic::ErrorCategory::FileNotFound);
    CHECK(loader.Status(fail_id) == mosaic::assets::LoadStatus::Failed);

    const auto stats = loader.Stats();
    CHECK(stats.submitted == 2u);
    CHECK(stats.completed == 0u);
    CHECK(stats.failed == 1u);
    CHECK(stats.cancelled == 1u);

    loader.Shutdown();
  }

  TEST_CASE("Request deduplication runs loader once and invokes all attached "
            "non-cancelled callbacks") {
    mosaic::assets::AsyncAssetLoader loader;

    std::atomic<u32> loader_invocations{0u};
    u32 cb1_hits = 0u;
    u32 cb2_hits = 0u;
    u32 cb3_hits = 0u;
    std::vector<u8> payload1;
    std::vector<u8> payload2;

    auto shared_loader = [&](std::string_view) -> mosaic::Result<std::vector<u8>> {
      loader_invocations.fetch_add(1u);
      return std::vector<u8>{0x10u, 0x20u, 0x30u, 0x40u};
    };

    const auto id1 = loader.RequestBytes(
        "textures/albedo.png", shared_loader,
        [&](std::string_view, mosaic::Result<std::vector<u8>> res) {
          REQUIRE(res.has_value());
          payload1 = *res;
          ++cb1_hits;
        },
        mosaic::assets::LoadPriority::Background);

    const auto id2 = loader.RequestBytes(
        "textures/albedo.png", shared_loader,
        [&](std::string_view, mosaic::Result<std::vector<u8>> res) {
          REQUIRE(res.has_value());
          payload2 = *res;
          ++cb2_hits;
        },
        mosaic::assets::LoadPriority::Critical);

    const auto id3 = loader.RequestBytes(
        "textures/albedo.png", shared_loader,
        [&](std::string_view, mosaic::Result<std::vector<u8>>) { ++cb3_hits; },
        mosaic::assets::LoadPriority::Normal);

    CHECK(id1 != id2);
    CHECK(id2 != id3);
    CHECK(loader.Stats().in_flight == 1u);
    CHECK(loader.Cancel(id3));

    loader.Initialize(1u);

    REQUIRE(WaitUntil([&]() { return loader.Stats().ready_queue == 1u; }));
    CHECK(loader.PollCompletions(16u) == 1u);

    CHECK(loader_invocations.load() == 1u);
    CHECK(cb1_hits == 1u);
    CHECK(cb2_hits == 1u);
    CHECK(cb3_hits == 0u);
    CHECK(payload1 == std::vector<u8>{0x10u, 0x20u, 0x30u, 0x40u});
    CHECK(payload2 == std::vector<u8>{0x10u, 0x20u, 0x30u, 0x40u});
    CHECK(loader.Status(id1) == mosaic::assets::LoadStatus::Ready);
    CHECK(loader.Status(id2) == mosaic::assets::LoadStatus::Ready);
    CHECK(loader.Status(id3) == mosaic::assets::LoadStatus::Cancelled);

    loader.Shutdown();
  }

  TEST_CASE("Debounced hot-reload collapses rapid bursts and invalidates an "
            "AssetCache") {
    mosaic::assets::AsyncAssetLoader loader;
    mosaic::assets::AssetCache<TestTextureTag, TestTexture> cache;

    u32 load_version = 0u;
    auto cache_loader = [&](std::string_view p) -> mosaic::Result<TestTexture> {
      ++load_version;
      return TestTexture{std::string(p), load_version};
    };

    auto h1_res = cache.GetOrLoad("textures/brick.png", cache_loader);
    REQUIRE(h1_res.has_value());
    CHECK(cache.Get(*h1_res)->version == 1u);

    std::vector<std::string> reloaded_paths;
    const u64 listener_id = loader.AddReloadListener([&](std::string_view rel_path) {
      reloaded_paths.emplace_back(rel_path);
      cache.Invalidate(rel_path);
    });
    CHECK(listener_id != 0u);

    /* Burst of rapid saves resets the debounce window (default 0.15s). */
    loader.NotifyFileChangedForTest("textures\\brick.png");
    CHECK(loader.PollHotReloads(0.08f) == 0u);
    loader.NotifyFileChangedForTest("textures/brick.png");
    CHECK(loader.PollHotReloads(0.08f) == 0u);
    loader.NotifyFileChangedForTest("textures/brick.png");
    CHECK(loader.PollHotReloads(0.08f) == 0u);
    CHECK(reloaded_paths.empty());

    /* Once the quiet window elapses, exactly one reload event fires. */
    CHECK(loader.PollHotReloads(0.10f) == 1u);
    REQUIRE(reloaded_paths.size() == 1u);
    CHECK(reloaded_paths[0] == "textures/brick.png");

    /* Cache entry was invalidated, so GetOrLoad fetches the updated asset. */
    auto h2_res = cache.GetOrLoad("textures/brick.png", cache_loader);
    REQUIRE(h2_res.has_value());
    CHECK(*h2_res != *h1_res);
    CHECK(cache.Get(*h2_res)->version == 2u);

    /* Removing the listener stops further notifications. */
    loader.RemoveReloadListener(listener_id);
    loader.NotifyFileChangedForTest("textures/brick.png");
    CHECK(loader.PollHotReloads(0.20f) == 1u);
    CHECK(reloaded_paths.size() == 1u);
  }

  TEST_CASE("Shutdown with pending and in-flight work exits cleanly without "
            "hanging") {
    mosaic::assets::AsyncAssetLoader loader;
    std::atomic<bool> worker_entered{false};
    std::atomic<bool> release_worker{false};

    loader.Initialize(1u);

    const auto running_id = loader.RequestBytes(
        "slow/first.bin",
        [&](std::string_view) -> mosaic::Result<std::vector<u8>> {
          worker_entered.store(true);
          while (!release_worker.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
          return std::vector<u8>{42u};
        },
        nullptr);

    REQUIRE(WaitUntil([&]() { return worker_entered.load(); }));

    std::atomic<u32> pending_executed{0u};
    const auto pending_id = loader.RequestBytes(
        "slow/second.bin",
        [&](std::string_view) -> mosaic::Result<std::vector<u8>> {
          pending_executed.fetch_add(1u);
          return std::vector<u8>{7u};
        },
        nullptr);

    std::thread unblocker([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      release_worker.store(true);
    });

    loader.Shutdown();
    unblocker.join();

    CHECK(loader.Status(running_id) == mosaic::assets::LoadStatus::Cancelled);
    auto load = [](std::string_view) -> mosaic::Result<std::vector<u8>> {
      return std::vector<u8>{};
    };
    CHECK(loader.RequestBytes("late", load, nullptr) == mosaic::assets::kInvalidAsyncRequest);
    CHECK(pending_executed.load() == 0u);
    CHECK(loader.Status(pending_id) == mosaic::assets::LoadStatus::Cancelled);
    CHECK(loader.Stats().in_flight == 0u);
    CHECK(loader.Stats().ready_queue == 0u);

    /* Repeated Shutdown() is a safe no-op. */
    loader.Shutdown();
  }

  TEST_CASE("Outstanding requests are bounded and cancellation frees a slot") {
    mosaic::assets::AsyncAssetLoader loader({.max_outstanding = 2u, .max_ready = 8u});
    auto load = [](std::string_view) -> mosaic::Result<std::vector<u8>> {
      return std::vector<u8>{1u};
    };
    const auto first = loader.RequestBytes("a", load, nullptr);
    const auto second = loader.RequestBytes("b", load, nullptr);
    CHECK(second != mosaic::assets::kInvalidAsyncRequest);
    CHECK(loader.RequestBytes("c", load, nullptr) == mosaic::assets::kInvalidAsyncRequest);
    CHECK(loader.RequestBytes("a", load, nullptr) == mosaic::assets::kInvalidAsyncRequest);
    CHECK(loader.Stats().rejected == 2u);

    CHECK(loader.Cancel(first));
    CHECK(loader.Stats().in_flight == 1u);
    CHECK(loader.RequestBytes("c", load, nullptr) != mosaic::assets::kInvalidAsyncRequest);

    loader.Initialize(2u);
    REQUIRE(WaitUntil([&]() { return loader.Stats().ready_queue == 2u; }));
    CHECK(loader.PollCompletions() == 2u);
    CHECK(loader.RequestBytes("d", load, nullptr) != mosaic::assets::kInvalidAsyncRequest);
  }

  TEST_CASE("A full ready queue pauses loading until completions are polled") {
    mosaic::assets::AsyncAssetLoader loader({.max_outstanding = 64u, .max_ready = 2u});
    std::atomic<u32> calls{0u};
    loader.Initialize(4u);
    for (u32 i = 0u; i < 6u; ++i) {
      loader.RequestBytes(
          "file" + std::to_string(i),
          [&](std::string_view) -> mosaic::Result<std::vector<u8>> {
            calls.fetch_add(1u);
            return std::vector<u8>{1u};
          },
          nullptr);
    }
    REQUIRE(WaitUntil([&]() { return loader.Stats().ready_queue == 2u; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(calls.load() == 2u);
    CHECK(loader.Stats().in_flight == 4u);

    u32 drained = 0u;
    REQUIRE(WaitUntil([&]() {
      drained += loader.PollCompletions();
      return drained == 6u;
    }));
    CHECK(calls.load() == 6u);
  }

  TEST_CASE("Replacing and stopping a busy directory watcher never deadlocks") {
    const auto root = std::filesystem::temp_directory_path() / "mosaic_async_watch";
    std::filesystem::create_directories(root);
    const std::string dir = root.string();
    {
      mosaic::assets::AsyncAssetLoader loader;
      loader.Initialize(1u);
      const auto probe = loader.WatchDirectory(dir.c_str(), 0.0f);
      if (!probe) {
        CHECK(probe.error().category == mosaic::ErrorCategory::UnsupportedFormat);
      } else {
        std::atomic<bool> done{false};
        std::thread writer([&]() {
          for (u32 i = 0u; !done.load(); ++i) {
            std::ofstream(root / ("f" + std::to_string(i % 8u))) << i;
          }
        });
        auto rewatch = [&]() {
          for (u32 i = 0u; i < 50u; ++i) {
            CHECK(loader.WatchDirectory(dir.c_str(), 0.0f).has_value());
          }
        };
        std::thread other(rewatch);
        rewatch();
        other.join();
        loader.StopWatching();
        CHECK(loader.WatchDirectory(dir.c_str(), 0.0f).has_value());
        /* Destruction stops a watcher that is still receiving events. */
        loader.Shutdown();
        done.store(true);
        writer.join();
        CHECK(loader.PollHotReloads(1.0f) == 0u);
      }
    }
    std::filesystem::remove_all(root);
  }

  TEST_CASE("A callback can cancel a later one of the same batch or shut the loader down") {
    using mosaic::assets::AsyncAssetLoader;
    using mosaic::assets::AsyncRequestId;
    AsyncAssetLoader loader;
    const auto load = [](std::string_view) -> mosaic::Result<std::vector<u8>> {
      return std::vector<u8>{7u};
    };
    std::vector<std::string> delivered;
    AsyncRequestId sibling = 0u;
    AsyncRequestId later = 0u;
    bool cancelled_sibling = false;
    bool cancelled_later = false;

    /* Two requests share the first load; a third has its own. */
    (void)loader.RequestBytes("a", load, [&](std::string_view, auto) {
      delivered.push_back("first");
      cancelled_sibling = loader.Cancel(sibling);
      cancelled_later = loader.Cancel(later);
    });
    sibling = loader.RequestBytes("a", load,
                                  [&](std::string_view, auto) { delivered.push_back("sibling"); });
    later = loader.RequestBytes("b", load,
                                [&](std::string_view, auto) { delivered.push_back("later"); });
    (void)loader.RequestBytes("c", load, [&](std::string_view, auto bytes) {
      CHECK(bytes.has_value());
      delivered.push_back("stop");
      loader.Shutdown();
    });
    (void)loader.RequestBytes(
        "d", load, [&](std::string_view, auto) { delivered.push_back("after shutdown"); });

    loader.Initialize(1u);
    SpinUntil([&] { return loader.Stats().ready_queue == 4u; });

    CHECK(loader.PollCompletions() == 2u);
    CHECK(cancelled_sibling);
    CHECK(cancelled_later);
    CHECK(delivered == std::vector<std::string>{"first", "stop"});
    const auto stats = loader.Stats();
    CHECK(stats.completed == 2u);
    CHECK(stats.cancelled == 3u);
    CHECK(loader.PollCompletions() == 0u);
  }

  TEST_CASE("A reload listener removed during a dispatch is not called") {
    mosaic::assets::AsyncAssetLoader loader;
    u64 second = 0u;
    u32 first_calls = 0u;
    u32 second_calls = 0u;
    (void)loader.AddReloadListener([&](std::string_view) {
      ++first_calls;
      loader.RemoveReloadListener(second);
    });
    second = loader.AddReloadListener([&](std::string_view) { ++second_calls; });

    loader.NotifyFileChangedForTest("a.txt");
    loader.NotifyFileChangedForTest("b.txt");
    CHECK(loader.PollHotReloads(1.0f) == 2u);
    CHECK(first_calls == 2u);
    CHECK(second_calls == 0u);
  }

  TEST_CASE("Cancelling from another thread either stops a delivery or reports that it cannot") {
    constexpr u32 kRequests = 256u;
    mosaic::assets::AsyncAssetLoader loader;
    loader.Initialize(4u);

    std::vector<mosaic::assets::AsyncRequestId> ids(kRequests);
    std::vector<std::atomic<u32>> delivered(kRequests);
    for (u32 i = 0u; i < kRequests; ++i) {
      /* Every second request shares its load with the one before. */
      ids[i] = loader.RequestBytes(
          "shared/" + std::to_string(i / 2u),
          [](std::string_view) -> mosaic::Result<std::vector<u8>> { return std::vector<u8>{1u}; },
          [&delivered, i](std::string_view, auto) { ++delivered[i]; },
          static_cast<mosaic::assets::LoadPriority>(i % 3u));
      REQUIRE(ids[i] != mosaic::assets::kInvalidAsyncRequest);
    }

    std::vector<u8> cancelled(kRequests, 0u);
    std::thread canceller([&] {
      for (u32 i = 0u; i < kRequests; i += 3u)
        cancelled[i] = loader.Cancel(ids[i]) ? 1u : 0u;
    });
    SpinUntil([&] {
      (void)loader.PollCompletions(7u);
      const auto stats = loader.Stats();
      return stats.completed + stats.cancelled == kRequests;
    });
    canceller.join();

    for (u32 i = 0u; i < kRequests; ++i) {
      CAPTURE(i);
      CHECK(delivered[i].load() == (cancelled[i] != 0u ? 0u : 1u));
    }
    loader.Shutdown();
  }

  TEST_CASE("WatchDirectory rejects non-finite and negative debounce values") {
    mosaic::assets::AsyncAssetLoader loader;
    const auto tmp = std::filesystem::temp_directory_path() / "mosaic_async_debounce_test";
    std::filesystem::create_directories(tmp);

    const f32 nan_val = std::numeric_limits<f32>::quiet_NaN();
    const f32 inf_val = std::numeric_limits<f32>::infinity();
    const auto r_nan = loader.WatchDirectory(tmp.string(), nan_val);
    CHECK_FALSE(r_nan.has_value());
    CHECK(r_nan.error().category == mosaic::ErrorCategory::InvalidArgument);

    const auto r_inf = loader.WatchDirectory(tmp.string(), inf_val);
    CHECK_FALSE(r_inf.has_value());
    CHECK(r_inf.error().category == mosaic::ErrorCategory::InvalidArgument);

    const auto r_neg = loader.WatchDirectory(tmp.string(), -0.1f);
    CHECK_FALSE(r_neg.has_value());
    CHECK(r_neg.error().category == mosaic::ErrorCategory::InvalidArgument);

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
  }

  TEST_CASE("Concurrent RequestBytes, WatchDirectory, and Shutdown stay race-free") {
    const auto tmp = std::filesystem::temp_directory_path() / "mosaic_async_shutdown_race";
    std::filesystem::create_directories(tmp);

    for (u32 iter = 0u; iter < 8u; ++iter) {
      mosaic::assets::AsyncAssetLoader loader;
      loader.Initialize(4u);

      std::atomic<bool> start{false};
      std::thread requester([&]() {
        while (!start.load(std::memory_order_acquire)) {
        }
        for (u32 i = 0u; i < 64u; ++i) {
          (void)loader.RequestBytes(
              "item_" + std::to_string(i),
              [](std::string_view) -> mosaic::Result<std::vector<u8>> {
                return std::vector<u8>{42u};
              },
              [](std::string_view, auto) {});
        }
      });
      std::thread watcher([&]() {
        while (!start.load(std::memory_order_acquire)) {
        }
        for (u32 i = 0u; i < 4u; ++i) {
          (void)loader.WatchDirectory(tmp.string(), 0.05f);
        }
      });

      start.store(true, std::memory_order_release);
      loader.Shutdown();
      requester.join();
      watcher.join();

      /* WatchDirectory after Shutdown must fail cleanly while stopping. */
      const auto post = loader.WatchDirectory(tmp.string(), 0.05f);
      CHECK_FALSE(post.has_value());
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
  }

} /* TEST_SUITE("AsyncAssetLoader") */
