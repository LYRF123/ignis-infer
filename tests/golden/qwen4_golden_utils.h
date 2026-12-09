#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>

#include "support/tiny_fixtures.h"

namespace ignis::test {

inline bool env_enabled(const char* name) {
  const auto* value = std::getenv(name);
  return value && std::string_view(value) == "1";
}

template <class T>
std::span<const T> tensor_span(const TensorView& tensor) {
  return {tensor.data_as<T>(), static_cast<size_t>(tensor.numel())};
}

inline std::vector<int32_t> all_indices(int64_t n) {
  std::vector<int32_t> indices(n);
  std::iota(indices.begin(), indices.end(), 0);
  return indices;
}

inline TensorView named(const SafetensorsFile& file, std::string_view prefix, std::string_view key) {
  return file.view(str_cat(prefix, key)).value();
}

struct TraceComparison {
  const SafetensorsFile& golden;
  std::string prefix;
  int64_t offset = 0;
  int64_t sparse_start = 0;
  bool tiny = false;
  bool check_streams = false;
  bool check_router = false;
  bool check_selection = false;
  int64_t router_compared = 0;
  int64_t router_exceptions = 0;
  int64_t mask_exceptions = 0;
  int32_t indexed = 0;
  double max_relative_l2 = 0;
  int32_t first_layer = INT32_MAX;

  Qwen4Trace trace() {
    indexed = 0;
    return {this, [](void* context, Qwen4Trace::Kind kind, int32_t layer,
                      const TensorView& a, const TensorView& b) {
      static_cast<TraceComparison*>(context)->observe(kind, layer, a, b);
    }};
  }

  void observe(Qwen4Trace::Kind kind, int32_t layer, const TensorView& a, const TensorView& b) {
    switch (kind) {
      case Qwen4Trace::Kind::kStreams:
        if (check_streams) streams(layer, a);
        break;
      case Qwen4Trace::Kind::kRouter:
        if (check_router) routers(layer, a);
        break;
      case Qwen4Trace::Kind::kSelection:
        if (check_selection) selections(a, b, indexed++);
        break;
    }
  }

  void streams(int32_t layer, const TensorView& actual) {
    const auto ref = named(golden, prefix, "streams").select(0, layer + 1).value();
    ASSERT_EQ(ref.dim(1), actual.dim(1));
    ASSERT_LE(offset + actual.dim(0), ref.dim(0));
    const auto got = tensor_span<float>(actual);
    const auto values = tensor_span<float>(ref).subspan(offset * ref.dim(1), got.size());
    double difference = 0, norm = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      const double d = double(got[i]) - values[i];
      difference += d * d;
      norm += double(values[i]) * values[i];
    }
    const auto measured = norm ? std::sqrt(difference / norm) : std::sqrt(difference);
    const auto relative = std::isfinite(measured) ? measured : std::numeric_limits<double>::infinity();
    const auto threshold = tiny ? 1e-6 : 1e-4;
    max_relative_l2 = std::max(max_relative_l2, relative);
    if (relative > threshold && first_layer == INT32_MAX) first_layer = layer;
    EXPECT_LE(relative, threshold) << "layer=" << layer << " offset=" << offset;
  }

  void routers(int32_t layer, const TensorView& actual) {
    const auto ref = named(golden, prefix, "router").select(0, layer).value();
    const auto gaps = named(golden, prefix, "router_margins").select(0, layer).value();
    ASSERT_EQ(ref.dim(1), actual.dim(1));
    ASSERT_LE(offset + actual.dim(0), ref.dim(0));
    const auto width = actual.dim(1);
    for (int64_t t = 0; t < actual.dim(0); ++t) {
      const auto* got = actual.data_as<int32_t>() + t * width;
      const auto* want = ref.data_as<int32_t>() + (t + offset) * width;
      ++router_compared;
      const auto gap = gaps.data_as<double>()[t + offset];
      if (!tiny && gap < 1e-5) {
        ++router_exceptions;
        continue;
      }
      for (int64_t j = 0; j < width; ++j) {
        EXPECT_NE(std::find(want, want + width, got[j]), want + width)
            << "layer=" << layer << " token=" << offset + t << " gap=" << gap;
      }
    }
  }

  void selections(const TensorView& actual, const TensorView& count, int32_t layer) {
    const auto ref = named(golden, prefix, "selection").select(0, layer).value();
    const auto gaps = named(golden, prefix, "selection_margins").select(0, layer).value();
    const auto peaks = named(golden, prefix, "selection_peaks").select(0, layer).value();
    ASSERT_EQ(ref.dim(1), actual.dim(1));
    const auto width = actual.dim(1);
    for (int64_t t = std::max<int64_t>(0, sparse_start - offset); t < actual.dim(0); ++t) {
      const auto i = offset + t - sparse_start;
      ASSERT_LT(i, ref.dim(0));
      const auto* wanted = ref.data_as<int32_t>() + i * width;
      const auto* got = actual.data_as<int32_t>() + t * width;
      const auto n = count.data_as<int32_t>()[t];
      if (std::equal(wanted, wanted + width, got)) continue;
      const auto gap = gaps.data_as<double>()[i];
      const auto max_score = peaks.data_as<double>()[i];
      if (!tiny && gap < 1e-5 * max_score) {
        ++mask_exceptions;
      } else {
        ADD_FAILURE() << "QSA layer=" << layer << " position=" << offset + t << " count=" << n
                      << " gap=" << gap << " max_score=" << max_score;
      }
    }
  }
};

inline double diff_f64(std::span<const float> actual, std::span<const double> expected) {
  if (actual.size() != expected.size()) return std::numeric_limits<double>::infinity();
  double maximum = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double a = actual[i], e = expected[i];
    if (!std::isfinite(a) || !std::isfinite(e)) return std::numeric_limits<double>::infinity();
    maximum = std::max(maximum, std::abs(a - e));
  }
  return maximum;
}

struct LogitMetrics {
  double max_abs = 0;
  double min_cosine = 1;
  size_t top1_checks = 0;
  size_t top5_checks = 0;

  void compare(std::span<const float> actual, std::span<const float> ref, std::span<const int32_t> ids = {},
               std::span<const double> values = {}) {
    ASSERT_EQ(actual.size(), ref.size());
    double dot = 0, sum_a = 0, sum_b = 0, diff = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      const double a = actual[i], b = ref[i];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        max_abs = std::numeric_limits<double>::infinity();
        ADD_FAILURE() << "Non-finite logit at index " << i << " actual=" << a << " reference=" << b;
        return;
      }
      dot += a * b;
      sum_a += a * a;
      sum_b += b * b;
      diff = std::max(diff, std::abs(a - b));
    }
    const double cos = dot / std::sqrt(sum_a * sum_b);
    max_abs = std::max(max_abs, diff);
    min_cosine = std::min(min_cosine, cos);
    EXPECT_LE(diff, 5e-3);
    EXPECT_GE(cos, 0.99999);
    if (ids.empty()) return;
    ASSERT_GE(ids.size(), 6u);
    ASSERT_EQ(ids.size(), values.size());
    if (values[0] - values[1] >= 1e-2) {
      EXPECT_EQ(argmax(actual), static_cast<size_t>(ids[0]));
      ++top1_checks;
    }
    if (values[4] - values[5] >= 1e-2) {
      auto order = all_indices(actual.size());
      std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](int32_t a, int32_t b) {
        return actual[a] == actual[b] ? a < b : actual[a] > actual[b];
      });
      EXPECT_TRUE(std::is_permutation(order.begin(), order.begin() + 5, ids.begin()));
      ++top5_checks;
    }
  }
};

}  // namespace ignis::test
