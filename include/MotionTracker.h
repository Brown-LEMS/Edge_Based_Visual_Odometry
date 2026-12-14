#ifndef MOTION_TRACKER_H
#define MOTION_TRACKER_H

#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "utility.h"
#include "Dataset.h"
#include "Temporal_Matches.h"
#include "Temporal_Matches_GPU.h"

struct Quad_for_Pose_Solution
{
    size_t KF_stereo_mate_index;
    size_t candidate_quad_index;
    Eigen::Vector3d Gamma;
    Eigen::Vector3d Gamma_bar;
    Eigen::Vector3d Tangent;
    Eigen::Vector3d Tangent_bar;

    bool b_is_veridical;

    //> GPU path: snapshot CF left observation and mate ids (safe after filtered_matches goes out of scope).
    int gpu_kf_mate_idx = -1;
    int gpu_cf_mate_idx = -1;
    double cf_left_obs_x = 0.0;
    double cf_left_obs_y = 0.0;

    //> Optional non-owning link when final_quad_matches remains stable for the quad's lifetime.
    const Temporal_Refined_Quad_Match *gpu_quad_match = nullptr;
};

struct Quad_Pair_Evaluation_Metrics
{
    std::string stage_name;
    double recall;
    double precision;
    size_t num_of_surviving_veridical_quad_pairs;
    double rot_err;
    double trans_err;
    size_t num_of_iterations;
    double inlier_ratio;
};

//> Edited based on PoseLib: https://github.com/PoseLib/PoseLib/blob/master/PoseLib/types.h
struct Ransac_Options {
    size_t max_iterations = 2000;
    size_t min_iterations = 600;
    double dyn_num_trials_mult = 3.0;
    double success_prob = 0.95;
    double max_reprojection_location_error = 2.0; //> in pixels
    double max_reprojection_orientation_error = 5.0; 
    unsigned long seed = 0; //> 0 for deterministic behavior (uses fixed seed 42); non-zero values use std::random_device for different sequence each run
    size_t max_prosac_iterations = 100000;
    double top_rank_ordered_percentage = 0.55;
};

//> Edited based on PoseLib: https://github.com/PoseLib/PoseLib/blob/master/PoseLib/ransac_impl.h
//  and https://github.com/PoseLib/PoseLib/blob/master/PoseLib/types.h
struct Ransac_State {
    size_t refinements = 0;
    size_t iterations = 0;
    double inlier_ratio = 0;
    Camera_Pose best_pose_hypothesis;
    std::vector<size_t> inlier_indices;

    size_t best_minimal_inlier_count = 0;
    double best_minimal_msac_score = std::numeric_limits<double>::max();
    size_t dynamic_max_iter = 100000;
    double log_prob_missing_model = std::log(1.0 - 0.9999);
};

class MotionTracker {

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    typedef std::shared_ptr<MotionTracker> Ptr;

    //> Constructor (nothing special)
    MotionTracker(Dataset::Ptr dataset);   

    void score_Pose_Hypothesis(const Camera_Pose &pose_hypothesis, const std::vector<Quad_for_Pose_Solution> &quads, \
        const std::vector<KF_Temporal_Edge_Quads> &quads_by_kf, const Ransac_Options &opt, std::vector<size_t> &inlier_indices);

    //> GPU path: each Quad_for_Pose_Solution holds gpu_quad_match for observations/metadata.
    void score_Pose_Hypothesis(const Camera_Pose &pose_hypothesis, const std::vector<Quad_for_Pose_Solution> &quads,
        const Ransac_Options &opt, std::vector<size_t> &inlier_indices);

    /** One text row per quad (whitespace-separated): GT reprojection vs CF left center; plot in visualization/visualize_gt_reprojection.m */
    void save_GT_reprojection_table_for_matlab(const Camera_Pose &rel_pose_gt, const std::vector<Quad_for_Pose_Solution> &quads,
        const std::vector<KF_Temporal_Edge_Quads> &quads_by_kf, const Ransac_Options &opt, const std::string &file_path,
        size_t current_frame_index);

    void save_GT_reprojection_table_for_matlab(const Camera_Pose &rel_pose_gt, const std::vector<Quad_for_Pose_Solution> &quads,
        const Ransac_Options &opt, const std::string &file_path, size_t current_frame_index);

    /** Summarize GT reprojection / triangulation consistency (debug without GT correspondences). */
    void print_GT_reprojection_diagnostics(const Camera_Pose &rel_pose_gt,
        const std::vector<Quad_for_Pose_Solution> &quads, const Ransac_Options &opt,
        const std::string &label) const;

    std::vector<Quad_for_Pose_Solution> get_Quad_for_Pose_Solution(const std::vector<KF_Temporal_Edge_Quads> &quads_by_kf);

    //> Build pose quads directly from GPU temporal output (preserves GPU ambiguity ranking).
    std::vector<Quad_for_Pose_Solution> get_Quad_for_Pose_Solution_From_GPU_Matches(
        const std::vector<Temporal_Refined_Quad_Match> &final_quad_matches,
        const std::vector<final_stereo_edge_pair> &kf_stereo_mates_fallback);

    Camera_Pose estimate_Pose_From_a_Quad_Pair(const Quad_for_Pose_Solution &q1, const Quad_for_Pose_Solution &q2);
    bool estimate_Relative_Pose_From_Quad_Pairs(const std::vector<KF_Temporal_Edge_Quads> &quads_by_kf, const Ransac_Options &opt, Ransac_State &state);
    bool estimate_Relative_Pose_From_GPU_Quads(
        const std::vector<Quad_for_Pose_Solution> &quads_for_pose_solution,
        const Ransac_Options &opt, Ransac_State &state);

    //> Replace the RANSAC hypothesis with initial_relative_pose (KF -> CF) and run reprojection refinement.
    //  Restores the RANSAC state if that guess has fewer than 3 inliers.
    bool refine_Pose_From_Initial_Guess(
        const Camera_Pose &initial_relative_pose,
        const std::vector<Quad_for_Pose_Solution> &quads_for_pose_solution,
        const Ransac_Options &opt, Ransac_State &state);
    void get_Gammas_and_Tangents_From_Quads(const KF_Temporal_Edge_Quads &kvq, const size_t candidate_idx,
        Eigen::Vector3d &Gamma, Eigen::Vector3d &Gamma_bar, Eigen::Vector3d &Tangent, Eigen::Vector3d &Tangent_bar);
    void get_Gammas_and_Tangents_From_GPU_Quad(const Temporal_Refined_Quad_Match &match,
        const std::vector<final_stereo_edge_pair> &kf_stereo_mates_fallback,
        Eigen::Vector3d &Gamma, Eigen::Vector3d &Gamma_bar, Eigen::Vector3d &Tangent, Eigen::Vector3d &Tangent_bar);
    
    void save_Quad_for_Pose_Solution_to_File(Dataset &dataset, const std::vector<KF_Temporal_Edge_Quads> &quads_by_kf,
        const std::vector<Quad_for_Pose_Solution> &quads_for_pose_solution, const std::string &file_name);
    
    std::vector<Quad_Pair_Evaluation_Metrics> Solution_Constraints_Application(const std::vector<KF_Temporal_Edge_Quads> &quads_by_kf, const Camera_Pose &ground_truth_pose, const Ransac_Options &opt, Ransac_State &state);
    void Print_Quad_Pairs_Metrics_Statistics(const std::vector<std::vector<Quad_Pair_Evaluation_Metrics>> &all_quad_pair_evaluation_metrics, const bool b_print_average_metrics, std::ofstream &file_quad_pair_constraints_metrics);

private:

    //> Constraints applied to pairs of quads for finding the pose solution
    bool Apply_Normalized_Length_Constraint(const Quad_for_Pose_Solution &q1, const Quad_for_Pose_Solution &q2); 
    bool Apply_T1_Angle_Similarity_Constraint(const Quad_for_Pose_Solution &q1, const Quad_for_Pose_Solution &q2); 
    bool Apply_T2_Angle_Similarity_Constraint(const Quad_for_Pose_Solution &q1, const Quad_for_Pose_Solution &q2);
    bool Apply_Tangent_Angle_Similarity_Constraint(const Quad_for_Pose_Solution &q1, const Quad_for_Pose_Solution &q2);

    unsigned long get_seed_value_for_rng(const Ransac_Options &opt) {
        if (opt.seed == 0) 
        {
            return 42;  // Fixed seed for deterministic behavior
        } else {
            std::random_device rd;
            return rd();  // Random seed for non-deterministic behavior
        }
    }

    //> Pointers to the classes
    Utility::Ptr utility_tool = nullptr;
    Dataset::Ptr dataset;

    Eigen::Matrix3d Estimated_Rel_Rot;
    Eigen::Vector3d Estimated_Rel_Transl;

    bool Solution_Constrained_Pose_Estimation( \
        const std::vector<KF_Temporal_Edge_Quads> &quads_by_kf, \
        std::vector<Quad_for_Pose_Solution> quads_for_pose_solution, \
        std::vector<Quad_for_Pose_Solution> all_quads_for_pose_solution, \
        std::vector<std::pair<size_t, size_t>> picked_indices, \
        const Ransac_Options &opt, Ransac_State &state);

    bool run_Ransac_on_Quad_Pairs(
        const std::vector<Quad_for_Pose_Solution> &quads_for_pose_solution,
        const Ransac_Options &opt, Ransac_State &state,
        const std::vector<KF_Temporal_Edge_Quads> *quads_by_kf = nullptr);

    //> Gauss-Newton on state.best_pose_hypothesis. Location reprojection only; inliers are recomputed every iteration.
    bool refine_Pose_By_Reprojection(
        const std::vector<Quad_for_Pose_Solution> &quads_for_pose_solution,
        const Ransac_Options &opt, Ransac_State &state,
        const std::vector<KF_Temporal_Edge_Quads> *quads_by_kf);

    cv::Point2d get_cf_left_observation(const Quad_for_Pose_Solution &quad, const std::vector<KF_Temporal_Edge_Quads> *quads_by_kf) const;
};


#endif
