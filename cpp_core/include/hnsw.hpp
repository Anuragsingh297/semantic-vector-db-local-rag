#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>
#include "vector_math.hpp"

namespace vectordb {

class HNSWIndex {
public:
    HNSWIndex(size_t M = 16, size_t ef_construction = 100, size_t ef_search = 64, unsigned int seed = 42)
        : M_(M),
          M_max0_(M * 2),
          ef_construction_(ef_construction),
          ef_search_(ef_search),
          m_l_(1.0 / std::log(static_cast<double>(M))),
          rng_(seed) {}

    void insert(int external_id, const Vector& vec) {
        size_t new_idx = nodes_.size();
        int level = sample_level();

        Node node;
        node.external_id = external_id;
        node.vec = vec;
        node.neighbors.resize(static_cast<size_t>(level) + 1);
        nodes_.push_back(std::move(node));

        if (new_idx == 0) {
            entry_point_ = 0;
            max_level_ = level;
            return;
        }

        size_t curr = entry_point_;
        float curr_dist = l2_distance_sq(vec, nodes_[curr].vec);

        // Greedy descent on upper layers
        for (int lc = max_level_; lc > level; --lc) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t nb : nodes_[curr].neighbors[static_cast<size_t>(lc)]) {
                    float d = l2_distance_sq(vec, nodes_[nb].vec);
                    if (d < curr_dist) {
                        curr_dist = d;
                        curr = nb;
                        changed = true;
                    }
                }
            }
        }

        // Search and link on layers min(level, max_level_) down to 0
        int top_connect_level = std::min(level, max_level_);
        for (int lc = top_connect_level; lc >= 0; --lc) {
            auto candidates = search_layer(vec, curr, ef_construction_, static_cast<size_t>(lc));
            size_t max_links = (lc == 0) ? M_max0_ : M_;
            auto selected = select_neighbors(candidates, max_links);

            nodes_[new_idx].neighbors[static_cast<size_t>(lc)] = selected;

            for (size_t nb : selected) {
                auto& nb_links = nodes_[nb].neighbors[static_cast<size_t>(lc)];
                nb_links.push_back(new_idx);
                if (nb_links.size() > max_links) {
                    prune_neighbors(nb, static_cast<size_t>(lc), max_links);
                }
            }

            if (!candidates.empty()) {
                curr = candidates.front().second;
            }
        }

        if (level > max_level_) {
            max_level_ = level;
            entry_point_ = new_idx;
        }
    }

    std::vector<SearchResult> search(const Vector& query, size_t k, size_t ef_override = 0) const {
        if (nodes_.empty()) return {};

        size_t ef = std::max(k, ef_override > 0 ? ef_override : ef_search_);
        size_t curr = entry_point_;
        float curr_dist = l2_distance_sq(query, nodes_[curr].vec);

        for (int lc = max_level_; lc > 0; --lc) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t nb : nodes_[curr].neighbors[static_cast<size_t>(lc)]) {
                    float d = l2_distance_sq(query, nodes_[nb].vec);
                    if (d < curr_dist) {
                        curr_dist = d;
                        curr = nb;
                        changed = true;
                    }
                }
            }
        }

        auto candidates = search_layer(query, curr, ef, 0);
        std::vector<SearchResult> results;
        size_t count = std::min(k, candidates.size());
        results.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            results.push_back({nodes_[candidates[i].second].external_id, std::sqrt(candidates[i].first)});
        }
        return results;
    }

    size_t size() const { return nodes_.size(); }

private:
    struct Node {
        int external_id;
        Vector vec;
        std::vector<std::vector<size_t>> neighbors;
    };

    size_t M_;
    size_t M_max0_;
    size_t ef_construction_;
    size_t ef_search_;
    double m_l_;
    std::mt19937 rng_;

    std::vector<Node> nodes_;
    size_t entry_point_ = 0;
    int max_level_ = -1;

    int sample_level() {
        std::uniform_real_distribution<double> dist(1e-9, 1.0);
        return static_cast<int>(std::floor(-std::log(dist(rng_)) * m_l_));
    }

    std::vector<std::pair<float, size_t>> search_layer(
        const Vector& query, size_t entry_idx, size_t ef, size_t layer) const {
        using Pair = std::pair<float, size_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
        std::priority_queue<Pair> top_results;
        std::unordered_set<size_t> visited;

        float entry_dist = l2_distance_sq(query, nodes_[entry_idx].vec);
        visited.insert(entry_idx);
        candidates.emplace(entry_dist, entry_idx);
        top_results.emplace(entry_dist, entry_idx);

        while (!candidates.empty()) {
            auto [c_dist, c_idx] = candidates.top();
            candidates.pop();

            if (c_dist > top_results.top().first && top_results.size() >= ef) {
                break;
            }

            if (layer >= nodes_[c_idx].neighbors.size()) continue;
            for (size_t nb : nodes_[c_idx].neighbors[layer]) {
                if (visited.insert(nb).second) {
                    float d = l2_distance_sq(query, nodes_[nb].vec);
                    if (top_results.size() < ef || d < top_results.top().first) {
                        candidates.emplace(d, nb);
                        top_results.emplace(d, nb);
                        if (top_results.size() > ef) {
                            top_results.pop();
                        }
                    }
                }
            }
        }

        std::vector<Pair> ordered;
        ordered.reserve(top_results.size());
        while (!top_results.empty()) {
            ordered.push_back(top_results.top());
            top_results.pop();
        }
        std::reverse(ordered.begin(), ordered.end());
        return ordered;
    }

    static std::vector<size_t> select_neighbors(const std::vector<std::pair<float, size_t>>& candidates, size_t max_links) {
        std::vector<size_t> selected;
        size_t limit = std::min(max_links, candidates.size());
        selected.reserve(limit);
        for (size_t i = 0; i < limit; ++i) {
            selected.push_back(candidates[i].second);
        }
        return selected;
    }

    void prune_neighbors(size_t node_idx, size_t layer, size_t max_links) {
        auto& links = nodes_[node_idx].neighbors[layer];
        std::vector<std::pair<float, size_t>> scored;
        scored.reserve(links.size());
        for (size_t nb : links) {
            scored.emplace_back(l2_distance_sq(nodes_[node_idx].vec, nodes_[nb].vec), nb);
        }
        std::sort(scored.begin(), scored.end());
        links.clear();
        for (size_t i = 0; i < std::min(max_links, scored.size()); ++i) {
            links.push_back(scored[i].second);
        }
    }
};

}  // namespace vectordb
