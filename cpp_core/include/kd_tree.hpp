#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <queue>
#include <utility>
#include <vector>
#include "vector_math.hpp"

namespace vectordb {

class KDTreeIndex {
public:
    void insert(int id, const Vector& vec) {
        items_.push_back({id, vec});
        built_ = false;
    }

    void build() {
        std::vector<size_t> indices(items_.size());
        for (size_t i = 0; i < items_.size(); ++i) indices[i] = i;
        root_ = build_recursive(indices, 0, indices.size(), 0);
        built_ = true;
    }

    std::vector<SearchResult> search(const Vector& query, size_t k) {
        if (!built_) build();
        using Pair = std::pair<float, int>;
        std::priority_queue<Pair> max_heap;
        search_recursive(root_.get(), query, k, max_heap);

        std::vector<SearchResult> results;
        results.reserve(max_heap.size());
        while (!max_heap.empty()) {
            results.push_back({max_heap.top().second, std::sqrt(max_heap.top().first)});
            max_heap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    size_t size() const { return items_.size(); }

private:
    struct Item {
        int id;
        Vector vec;
    };

    struct Node {
        size_t item_idx;
        size_t split_dim;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
    };

    std::vector<Item> items_;
    std::unique_ptr<Node> root_;
    bool built_ = false;

    std::unique_ptr<Node> build_recursive(std::vector<size_t>& indices, size_t left, size_t right, size_t depth) {
        if (left >= right) return nullptr;

        size_t dims = items_[indices[left]].vec.size();
        size_t axis = depth % dims;
        size_t mid = left + (right - left) / 2;

        std::nth_element(
            indices.begin() + static_cast<long>(left),
            indices.begin() + static_cast<long>(mid),
            indices.begin() + static_cast<long>(right),
            [&](size_t a, size_t b) {
                return items_[a].vec[axis] < items_[b].vec[axis];
            }
        );

        auto node = std::make_unique<Node>();
        node->item_idx = indices[mid];
        node->split_dim = axis;
        node->left = build_recursive(indices, left, mid, depth + 1);
        node->right = build_recursive(indices, mid + 1, right, depth + 1);
        return node;
    }

    void search_recursive(const Node* node, const Vector& query, size_t k,
                          std::priority_queue<std::pair<float, int>>& max_heap) const {
        if (!node) return;

        const Item& item = items_[node->item_idx];
        float dist_sq = l2_distance_sq(query, item.vec);

        if (max_heap.size() < k) {
            max_heap.emplace(dist_sq, item.id);
        } else if (dist_sq < max_heap.top().first) {
            max_heap.pop();
            max_heap.emplace(dist_sq, item.id);
        }

        size_t axis = node->split_dim;
        float diff = query[axis] - item.vec[axis];
        const Node* near_branch = diff < 0 ? node->left.get() : node->right.get();
        const Node* far_branch  = diff < 0 ? node->right.get() : node->left.get();

        search_recursive(near_branch, query, k, max_heap);

        if (max_heap.size() < k || (diff * diff) < max_heap.top().first) {
            search_recursive(far_branch, query, k, max_heap);
        }
    }
};

}  // namespace vectordb
