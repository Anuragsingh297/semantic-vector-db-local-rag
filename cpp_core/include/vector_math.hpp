#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

namespace vectordb {

using Vector = std::vector<float>;

inline float dot_product(const Vector& a, const Vector& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimension mismatch");
    }
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline float l2_norm(const Vector& v) {
    return std::sqrt(dot_product(v, v));
}

inline float l2_distance_sq(const Vector& a, const Vector& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimension mismatch");
    }
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

inline float cosine_distance(const Vector& a, const Vector& b) {
    float denom = l2_norm(a) * l2_norm(b);
    if (denom < 1e-12f) return 1.0f;
    float sim = dot_product(a, b) / denom;
    if (sim > 1.0f) sim = 1.0f;
    if (sim < -1.0f) sim = -1.0f;
    return 1.0f - sim;
}

struct SearchResult {
    int id;
    float distance;
};

}  // namespace vectordb
