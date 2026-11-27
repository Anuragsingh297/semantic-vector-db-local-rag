#pragma once

#include <algorithm>
#include <queue>
#include <utility>
#include <vector>
#include "vector_math.hpp"

namespace vectordb {

class BruteForceIndex {
public:
    void insert(int id, const Vector& vec) {
        ids_.push_back(id);
        vectors_.push_back(vec);
    }

    std::vector<SearchResult> search(const Vector& query, size_t k) const {
        using Pair = std::pair<float, int>;
        std::priority_queue<Pair> max_heap;

        for (size_t i = 0; i < vectors_.size(); ++i) {
            float dist = l2_distance_sq(query, vectors_[i]);
            if (max_heap.size() < k) {
                max_heap.emplace(dist, ids_[i]);
            } else if (dist < max_heap.top().first) {
                max_heap.pop();
                max_heap.emplace(dist, ids_[i]);
            }
        }

        std::vector<SearchResult> results;
        results.reserve(max_heap.size());
        while (!max_heap.empty()) {
            results.push_back({max_heap.top().second, std::sqrt(max_heap.top().first)});
            max_heap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    size_t size() const { return vectors_.size(); }

private:
    std::vector<int> ids_;
    std::vector<Vector> vectors_;
};

}  // namespace vectordb
