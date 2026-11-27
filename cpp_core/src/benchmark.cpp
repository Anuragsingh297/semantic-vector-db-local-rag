#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "brute_force.hpp"
#include "hnsw.hpp"
#include "kd_tree.hpp"

using namespace vectordb;
using Clock = std::chrono::high_resolution_clock;

static double compute_recall(const std::vector<SearchResult>& truth, const std::vector<SearchResult>& approx) {
    std::unordered_set<int> gt;
    for (const auto& r : truth) gt.insert(r.id);
    size_t hits = 0;
    for (const auto& r : approx) {
        if (gt.count(r.id)) ++hits;
    }
    return truth.empty() ? 0.0 : static_cast<double>(hits) / static_cast<double>(truth.size());
}

int main() {
    const size_t N = 2500;
    const size_t DIM = 32;
    const size_t NUM_QUERIES = 100;
    const size_t K = 10;

    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Generate clustered embeddings to mirror real semantic vector spaces
    const size_t NUM_CLUSTERS = 8;
    std::vector<Vector> centers(NUM_CLUSTERS, Vector(DIM));
    for (auto& c : centers) {
        for (float& x : c) x = gauss(rng) * 3.0f;
    }

    std::vector<Vector> data(N, Vector(DIM));
    for (size_t i = 0; i < N; ++i) {
        const auto& center = centers[i % NUM_CLUSTERS];
        for (size_t d = 0; d < DIM; ++d) {
            data[i][d] = center[d] + gauss(rng) * 0.65f;
        }
    }

    std::vector<Vector> queries(NUM_QUERIES, Vector(DIM));
    for (size_t i = 0; i < NUM_QUERIES; ++i) {
        const auto& center = centers[i % NUM_CLUSTERS];
        for (size_t d = 0; d < DIM; ++d) {
            queries[i][d] = center[d] + gauss(rng) * 0.65f;
        }
    }

    BruteForceIndex bf;
    KDTreeIndex kdtree;
    HNSWIndex hnsw(16, 100, 64, 42);

    auto t0 = Clock::now();
    for (size_t i = 0; i < N; ++i) bf.insert(static_cast<int>(i), data[i]);
    double bf_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    t0 = Clock::now();
    for (size_t i = 0; i < N; ++i) kdtree.insert(static_cast<int>(i), data[i]);
    kdtree.build();
    double kd_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    t0 = Clock::now();
    for (size_t i = 0; i < N; ++i) hnsw.insert(static_cast<int>(i), data[i]);
    double hnsw_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    // Benchmark Queries
    std::vector<std::vector<SearchResult>> gt_results(NUM_QUERIES);
    t0 = Clock::now();
    for (size_t q = 0; q < NUM_QUERIES; ++q) {
        gt_results[q] = bf.search(queries[q], K);
    }
    double bf_query_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / NUM_QUERIES;

    double kd_recall_sum = 0.0;
    t0 = Clock::now();
    for (size_t q = 0; q < NUM_QUERIES; ++q) {
        auto res = kdtree.search(queries[q], K);
        kd_recall_sum += compute_recall(gt_results[q], res);
    }
    double kd_query_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / NUM_QUERIES;

    double hnsw_recall_sum = 0.0;
    t0 = Clock::now();
    for (size_t q = 0; q < NUM_QUERIES; ++q) {
        auto res = hnsw.search(queries[q], K, 64);
        hnsw_recall_sum += compute_recall(gt_results[q], res);
    }
    double hnsw_query_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / NUM_QUERIES;

    double kd_recall = kd_recall_sum / NUM_QUERIES;
    double hnsw_recall = hnsw_recall_sum / NUM_QUERIES;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== C++17 VectorDB Benchmark (N=" << N << ", D=" << DIM << ", K=" << K << ") ===\n";
    std::cout << "Brute Force | Build: " << bf_build_ms << " ms | Avg Query: " << bf_query_ms
              << " ms | QPS: " << (1000.0 / bf_query_ms) << " | Recall@10: 1.0000\n";
    std::cout << "KD-Tree     | Build: " << kd_build_ms << " ms | Avg Query: " << kd_query_ms
              << " ms | QPS: " << (1000.0 / kd_query_ms) << " | Recall@10: " << kd_recall << "\n";
    std::cout << "HNSW        | Build: " << hnsw_build_ms << " ms | Avg Query: " << hnsw_query_ms
              << " ms | QPS: " << (1000.0 / hnsw_query_ms) << " | Recall@10: " << hnsw_recall << "\n";

    std::ofstream out("reports/cpp_benchmark.json");
    if (out.is_open()) {
        out << "{\n"
            << "  \"dataset_size\": " << N << ",\n"
            << "  \"dimensions\": " << DIM << ",\n"
            << "  \"top_k\": " << K << ",\n"
            << "  \"results\": [\n"
            << "    {\"index\": \"Brute Force\", \"build_ms\": " << bf_build_ms << ", \"avg_query_ms\": " << bf_query_ms
            << ", \"qps\": " << (1000.0 / bf_query_ms) << ", \"recall_at_10\": 1.0},\n"
            << "    {\"index\": \"KD-Tree\", \"build_ms\": " << kd_build_ms << ", \"avg_query_ms\": " << kd_query_ms
            << ", \"qps\": " << (1000.0 / kd_query_ms) << ", \"recall_at_10\": " << kd_recall << "},\n"
            << "    {\"index\": \"HNSW\", \"build_ms\": " << hnsw_build_ms << ", \"avg_query_ms\": " << hnsw_query_ms
            << ", \"qps\": " << (1000.0 / hnsw_query_ms) << ", \"recall_at_10\": " << hnsw_recall << "}\n"
            << "  ]\n"
            << "}\n";
    }
    return 0;
}
