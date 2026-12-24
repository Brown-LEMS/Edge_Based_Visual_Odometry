#ifndef PIPELINE_CPP
#define PIPELINE_CPP

#include <opencv2/opencv.hpp>
#include <opencv2/xfeatures2d.hpp>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <Eigen/Core>
#include <Eigen/Dense>
#include "Pipeline.h"
#include "definitions.h"

Pipeline::Pipeline(Dataset::Ptr dataset) : dataset_(dataset)
{
    //> Loading the dataset
    dataset_->load_dataset(dataset_->get_dataset_type(), left_ref_disparity_maps, right_ref_disparity_maps, left_occlusion_masks, right_occlusion_masks);

    //> Initialize the pointers to the classes
    stereo_matches_engine = std::make_shared<Stereo_Matches>();
    temporal_matches_engine = std::make_shared<Temporal_Matches>(dataset_);
    utility_tool = std::make_shared<Utility>();
    motion_tracker_engine = std::make_shared<MotionTracker>(dataset_);

    //> Open the file stream for writing timing statistics
    std::string timing_statistics_file_name = dataset_->get_output_path() + "/timing_statistics.txt";
    std::string stereo_matches_timing_statistics_file_name = dataset_->get_output_path() + "/stereo_matches_timing_statistics.txt";
    std::string temporal_matches_timing_statistics_file_name = dataset_->get_output_path() + "/temporal_matches_timing_statistics.txt";
    timing_statistics_file.open(timing_statistics_file_name);
    stereo_matches_timing_statistics_file.open(stereo_matches_timing_statistics_file_name);
    temporal_matches_timing_statistics_file.open(temporal_matches_timing_statistics_file_name);
}

bool Pipeline::Add_Stereo_Frame()
{
    do
    {
        if (b_end_pipeline_for_debug) {
            break;
        }
        switch (status_)
        {
        case PipelineStatus::STATUS_IMG_PREPARATION:
            //> Preparing images
            LOG_STATUS("IMG_PREPARATION");
            prepare_Stereo_Images();
            break;
        case PipelineStatus::STATUS_GET_STEREO_EDGE_CORRESPONDENCES:
            //> Get stereo edge correspondences
            LOG_STATUS("GET_STEREO_EDGE_CORRESPONDENCES");
            // get_Stereo_Edge_Correspondences();
            get_Stereo_Edge_Correspondences_GPU();
            break;
        case PipelineStatus::STATUS_GET_TEMPORAL_EDGE_CORRESPONDENCES:
            //> Get temporal edge correspondences (keyframe <-> current frame)
            LOG_STATUS("GET_TEMPORAL_EDGE_CORRESPONDENCES");
            // get_Temporal_Edge_Correspondences();
            get_Temporal_Edge_Correspondences_GPU();
            break;
        case PipelineStatus::STATUS_GET_POSE_FROM_QUAD_PAIRS:
            //> Get pose from quad pairs
            LOG_STATUS("GET_POSE_FROM_QUAD_PAIRS");
            get_Pose_From_Quad_Pairs();
            break;
        case PipelineStatus::STATUS_KEYFRAME_DECISION:
            //> Make keyframe decision
            LOG_STATUS("KEYFRAME_DECISION");
            make_Keyframe_Decision();
            break;
        case PipelineStatus::STATUS_SYSTEM_EXIT:
            //> System exit
            LOG_STATUS("SYSTEM_EXIT");
            break;
        }
    } while (!send_control_to_main);

    return true;
}

void Pipeline::ProcessEdges(const cv::Mat &image, std::vector<Edge> &edges, bool is_left)
{
    std::cout << "Running third-order edge detector..." << std::endl;
    if (is_left) {
        TOED_left->get_Third_Order_Edges(image);
    }
    else {
        TOED_right->get_Third_Order_Edges(image);
    }
    edges = (is_left) ? TOED_left->toed_edges : TOED_right->toed_edges;
}

void Pipeline::prepare_Stereo_Images()
{
    if (dataset_->has_gt_disparity()) {
        current_frame.left_disparity_map = (stereo_current_frame_idx < left_ref_disparity_maps.size()) ? left_ref_disparity_maps[stereo_current_frame_idx] : cv::Mat();
        current_frame.right_disparity_map = (stereo_current_frame_idx < right_ref_disparity_maps.size()) ? right_ref_disparity_maps[stereo_current_frame_idx] : cv::Mat();
    }

    std::cout << std::endl << "Stereo Image Pair #" << stereo_current_frame_idx << std::endl;

    cv::Mat left_cur_undistorted, right_cur_undistorted;
    cv::undistort(current_frame.left_image, left_cur_undistorted, dataset_->get_left_calib_matrix_cvMat(), dataset_->get_left_dist_coeff_mat());
    cv::undistort(current_frame.right_image, right_cur_undistorted, dataset_->get_right_calib_matrix_cvMat(), dataset_->get_right_dist_coeff_mat());
    current_frame.left_image_undistorted = left_cur_undistorted;
    current_frame.right_image_undistorted = right_cur_undistorted;

    util_compute_Img_Gradients(current_frame.left_image_undistorted, current_frame.left_image_gradients_x, current_frame.left_image_gradients_y);
    util_compute_Img_Gradients(current_frame.right_image_undistorted, current_frame.right_image_gradients_x, current_frame.right_image_gradients_y);

    //> initialize the pointers of the third-order edge detector and the spatial grids
    if (get_Current_Frame_Index() == 0)
        initialize_TOED_and_Spatial_Grids();

    auto start_time_left = std::chrono::high_resolution_clock::now();
    ProcessEdges(left_cur_undistorted, dataset_->left_edges, true);
    auto end_time_left = std::chrono::high_resolution_clock::now();
    auto duration_left = std::chrono::duration_cast<std::chrono::milliseconds>(end_time_left - start_time_left);
    // std::cout << "Time taken by the third-order edge detector for the left image: " << duration_left.count() << " milliseconds" << std::endl;
    std::cout << "Number of edges on the left image: " << dataset_->left_edges.size() << std::endl;
    current_frame.left_edges = dataset_->left_edges;

    auto start_time_right = std::chrono::high_resolution_clock::now();
    ProcessEdges(right_cur_undistorted, dataset_->right_edges, false);
    auto end_time_right = std::chrono::high_resolution_clock::now();
    auto duration_right = std::chrono::duration_cast<std::chrono::milliseconds>(end_time_right - start_time_right);
    // std::cout << "Time taken by the third-order edge detector for the right image: " << duration_right.count() << " milliseconds" << std::endl;
    std::cout << "Number of edges on the right image: " << dataset_->right_edges.size() << std::endl;
    current_frame.right_edges = dataset_->right_edges;

    timing_statistics_file << duration_left.count() + duration_right.count() << " ";

    //> Shift to the next status
    status_ = PipelineStatus::STATUS_GET_STEREO_EDGE_CORRESPONDENCES;
    send_control_to_main = false;
}

void Pipeline::get_Stereo_Edge_Correspondences_GPU() 
{
    //> Set up the flattened fundamental matrix, left and right images, and the GPU device
    prepare_for_GPU_engine = std::make_shared<Prepare_For_GPU_Pipeline>(dataset_, current_frame, DEVICE_ID);
    left_cf_img_texture_ = prepare_for_GPU_engine->left_image_texture_;
    right_cf_img_texture_ = prepare_for_GPU_engine->right_image_texture_;

    //> Reset before allocate: frees the previous frame's GPU pipeline before this frame's cudaMalloc traffic (avoids a brief 2x VRAM spike).
    stereo_matches_engine_GPU.reset();

    Stereo_Matches_GPU_Timing_Statistics stereo_GPU_times;

    //> h_F, left_image_texture_, right_image_texture_ are created and passed to the stereo matches engine
    stereo_matches_engine_GPU = std::make_shared<Stereo_Matches_GPU_Pipeline>(dataset_, prepare_for_GPU_engine, current_frame, DEVICE_ID);
    stereo_GPU_times = stereo_matches_engine_GPU->get_stereo_edge_matching_GPU(stereo_current_frame_idx);
    collect_stereo_GPU_times.push_back(stereo_GPU_times);

    //> Host export and file write (We do not need this if we do GPU stereo + GPU temporal)
    stereo_matches_engine_GPU->retrieve_stereo_mates(current_frame, current_frame_stereo_edge_mates);
    std::cout << "Number of stereo edge matches: " << current_frame_stereo_edge_mates.size() << std::endl;

    //> output the results to files
    // stereo_matches_engine_GPU->write_finalized_matches_to_file(stereo_current_frame_idx);

    //> Transfer the ownership from the finished stereo GPU to Pipeline class members
    set_CF_Stereo_Matches_GPU_Pointers();

    //> Release GPU immediately; nothing else uses stereo_matches_engine_GPU until the next stereo pass.
    stereo_matches_engine_GPU.reset();

    //> If the current frame is the first frame, make current frame the keyframe
    if (get_Current_Frame_Index() == 0)
    {
        //> The pose of the first frame is the identity pose in the world frame
        current_frame.estimated_camera_pose = Camera_Pose(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
        first_frame_gt_camera_pose_ = current_frame.gt_camera_pose;
        save_Current_Estimated_Pose();

        set_Keyframe();
        increment_Current_Stereo_Frame_Index();
        status_ = PipelineStatus::STATUS_IMG_PREPARATION;
        send_control_to_main = true;
    }
    else
    {
        //> Shift to the next status
        status_ = PipelineStatus::STATUS_GET_TEMPORAL_EDGE_CORRESPONDENCES;
        send_control_to_main = false;
    }
}

void Pipeline::print_GPU_temporal_quad_ambiguity_distribution() const
{
    const std::vector<int> quads_per_kf_mate =
        count_gpu_quads_per_kf_mate(gpu_final_quad_matches, num_of_kf_stereo_matches);

    std::map<int, int> histogram;
    int num_kf_with_quads = 0;
    int num_kf_without_quads = 0;
    int max_quads_per_kf = 0;
    double sum_quads_matched_kf = 0.0;
    for (int count : quads_per_kf_mate) {
        ++histogram[count];
        if (count > 0) {
            ++num_kf_with_quads;
            sum_quads_matched_kf += count;
            max_quads_per_kf = std::max(max_quads_per_kf, count);
        } 
        else {
            ++num_kf_without_quads;
        }
    }

    const double mean_all_kf = static_cast<double>(gpu_final_quad_matches.size()) / static_cast<double>(std::max<size_t>(1, num_of_kf_stereo_matches));
    const double mean_matched_kf = (num_kf_with_quads > 0) ? (sum_quads_matched_kf) / (static_cast<double>(num_kf_with_quads)) : (0.0);
    const double ambiguity_matched_kf = mean_matched_kf - 1.0;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "[Temporal GPU] Ambiguity after quad construction (KF "
              << stereo_key_frame_idx << " -> CF " << stereo_current_frame_idx << "):\n"
              << "  Total KF stereo mates: " << num_of_kf_stereo_matches << "\n"
              << "  Total final quads: " << gpu_final_quad_matches.size() << "\n"
              << "  KF mates with >=1 final quad: " << num_kf_with_quads
              << " (" << 100.0 * num_kf_with_quads / std::max<size_t>(1, num_of_kf_stereo_matches) << "%)\n"
              << "  KF mates with 0 final quads: " << num_kf_without_quads << "\n"
              << "  Unambiguous KF mates (exactly 1 quad): " << histogram[1] << "\n"
              << "  Mean quads / all KF mates: " << mean_all_kf << "\n"
              << "  Mean quads / matched KF mates: " << mean_matched_kf
              << " (ambiguity = " << ambiguity_matched_kf << ")\n"
              << "  Max quads per KF mate: " << max_quads_per_kf << "\n"
              << "  Histogram (#final quads -> #KF mates):\n";
    for (const auto &entry : histogram) {
        std::cout << "    " << entry.first << " quad(s): " << entry.second << " KF mate(s)\n";
    }

    const std::string output_dir = dataset_->get_output_path();
    if (output_dir.empty()) {
        return;
    }

    const std::string suffix = "_kf" + std::to_string(stereo_key_frame_idx) +
                               "_cf" + std::to_string(stereo_current_frame_idx);
    const std::string per_kf_fname = output_dir + "/gpu_temporal_ambiguity" + suffix + ".txt";
    const std::string hist_fname = output_dir + "/gpu_temporal_ambiguity_hist" + suffix + ".txt";

    std::ofstream per_kf_out(per_kf_fname);
    if (per_kf_out.is_open()) {
        per_kf_out << "# GPU temporal quad ambiguity (final quads per KF mate) | KF "
                   << stereo_key_frame_idx << " -> CF " << stereo_current_frame_idx << "\n";
        per_kf_out << "# Total KF mates: " << num_of_kf_stereo_matches << "\n";
        per_kf_out << "# Total final quads: " << gpu_final_quad_matches.size() << "\n";
        per_kf_out << "num_final_quads\n";
        for (int count : quads_per_kf_mate) {
            per_kf_out << count << "\n";
        }
        per_kf_out.close();
        std::cout << "  Wrote per-KF ambiguity to " << per_kf_fname << "\n";
    } 
    else {
        std::cerr << "Error: Could not open file for writing: " << per_kf_fname << std::endl;
    }

    std::ofstream hist_out(hist_fname);
    if (hist_out.is_open()) {
        hist_out << "# Ambiguity histogram: num_final_quads num_kf_mates\n";
        hist_out << "# KF " << stereo_key_frame_idx << " -> CF " << stereo_current_frame_idx << "\n";
        for (const auto &entry : histogram) {
            hist_out << entry.first << " " << entry.second << "\n";
        }
        hist_out.close();
        std::cout << "  Wrote histogram to " << hist_fname << "\n";
    } 
    else {
        std::cerr << "Error: Could not open file for writing: " << hist_fname << std::endl;
    }
}

void Pipeline::get_Temporal_Edge_Correspondences_GPU()
{
    LOG_INFO("Finding temporal edge correspondences (GPU) (" + std::to_string(get_Keyframe_Index()) + "->" + std::to_string(get_Current_Frame_Index()) + ")");

    //> Reset before allocate: avoids a brief 2x VRAM spike
    temporal_matches_engine_GPU.reset();

    //> Grow the temporal search window with keyframe gap so retained keyframes can still track.
    const size_t frame_gap = (stereo_current_frame_idx > stereo_key_frame_idx) ? (stereo_current_frame_idx - stereo_key_frame_idx) : (1);
    const float search_radius = std::min(
        static_cast<float>(TEMPORAL_SEARCH_RADIUS_MAX_PIXELS),
        static_cast<float>(TEMPORAL_SEARCH_RADIUS_PIXELS) * static_cast<float>(std::max<size_t>(1, frame_gap)));

    Temporal_Matches_GPU_Timing_Statistics temporal_GPU_times;
    temporal_matches_engine_GPU = std::make_shared<Temporal_Matches_GPU_Pipeline>(
        dataset_, current_frame, 
        num_of_kf_stereo_matches, num_of_cf_stereo_matches,
        d_kf_stereo_matches, d_cf_stereo_matches,
        d_kf_left_patches, d_cf_left_patches,
        d_kf_right_patches, d_cf_right_patches,
        d_kf_left_sift_descriptors, d_cf_left_sift_descriptors,
        left_kf_img_texture_.texObj, right_kf_img_texture_.texObj,
        right_cf_img_texture_.texObj, left_cf_img_texture_.texObj,
        DEVICE_ID,
        search_radius);

    //> Main temporal edge matching pipeline in GPU
    temporal_GPU_times = temporal_matches_engine_GPU->get_temporal_edge_matching_GPU();

    //> Retrieve finalized temporal quads for downstream use (already ranked by ambiguity).
    //  kf_stereo_mate still points into the temporal engine until own_gpu_quad_kf_mates runs.
    gpu_final_quad_matches.clear();
    temporal_matches_engine_GPU->retrieve_final_quad_matches(gpu_final_quad_matches);

#if ENABLE_QUAD_PROPAGATION
    GpuAdjacentQuadSnapshot last_hop;
    bool have_last_hop = false;
    if (frame_gap <= 1) {
        push_gpu_adjacent_quad_snapshot(stereo_key_frame_idx, stereo_current_frame_idx, gpu_final_quad_matches);
        std::cout << "GPU quad propagation: stored adjacent hop "
                  << stereo_key_frame_idx << "->" << stereo_current_frame_idx
                  << " (" << gpu_final_quad_matches.size() << " quads)" << std::endl;
    } else {
        if (previous_frame_gpu_.valid
            && previous_frame_gpu_.frame_idx + 1 == stereo_current_frame_idx
            && previous_frame_gpu_.num_matches > 0
            && previous_frame_gpu_.d_matches != nullptr) {
            auto adjacent_engine = std::make_shared<Temporal_Matches_GPU_Pipeline>(
                dataset_, current_frame,
                previous_frame_gpu_.num_matches, num_of_cf_stereo_matches,
                previous_frame_gpu_.d_matches, d_cf_stereo_matches,
                previous_frame_gpu_.d_left_patches, d_cf_left_patches,
                previous_frame_gpu_.d_right_patches, d_cf_right_patches,
                previous_frame_gpu_.d_left_sift, d_cf_left_sift_descriptors,
                previous_frame_gpu_.left_tex.texObj, previous_frame_gpu_.right_tex.texObj,
                right_cf_img_texture_.texObj, left_cf_img_texture_.texObj,
                DEVICE_ID,
                static_cast<float>(TEMPORAL_SEARCH_RADIUS_PIXELS));
            const Temporal_Matches_GPU_Timing_Statistics adjacent_times = adjacent_engine->get_temporal_edge_matching_GPU();
            collect_temporal_GPU_times.push_back(adjacent_times);
            std::vector<Temporal_Refined_Quad_Match> adjacent_quads;
            adjacent_engine->retrieve_final_quad_matches(adjacent_quads);
            last_hop = make_gpu_adjacent_quad_snapshot(previous_frame_gpu_.frame_idx, stereo_current_frame_idx, adjacent_quads);
            have_last_hop = true;
            adjacent_engine.reset();
            std::cout << "GPU quad propagation: adjacent hop "
                      << previous_frame_gpu_.frame_idx << "->" << stereo_current_frame_idx
                      << " (" << adjacent_quads.size() << " quads)" << std::endl;
        } else {
            LOG_WARNING("GPU quad propagation: no adjacent stereo state for frame " + std::to_string(stereo_current_frame_idx - 1));
        }
        release_previous_frame_gpu_for_propagation();

        if (have_last_hop) {
            const size_t direct_count = gpu_final_quad_matches.size();
            std::vector<Temporal_Refined_Quad_Match> chained;
            if (try_chain_gpu_quads(stereo_key_frame_idx, stereo_current_frame_idx, last_hop, chained)) {
                std::unordered_set<uint64_t> seen;
                seen.reserve(gpu_final_quad_matches.size() + chained.size());
                for (const auto &quad : gpu_final_quad_matches) {
                    seen.insert((static_cast<uint64_t>(static_cast<uint32_t>(quad.kf_mate_idx)) << 32)
                                | static_cast<uint32_t>(quad.cf_mate_idx));
                }
                size_t added = 0;
                for (const auto &quad : chained) {
                    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(quad.kf_mate_idx)) << 32)
                                         | static_cast<uint32_t>(quad.cf_mate_idx);
                    if (seen.insert(key).second) {
                        gpu_final_quad_matches.push_back(quad);
                        ++added;
                    }
                }
                std::cout << "GPU quad propagation (" << stereo_key_frame_idx << "->" << stereo_current_frame_idx
                          << "): direct " << direct_count
                          << ", chained " << chained.size()
                          << ", added " << added << std::endl;
            }
        }
    }
#endif

    //> Drop every quad of a KF edge that matches too many CF edges, then own the survivors.
    discard_ambiguous_gpu_quads(gpu_final_quad_matches);
    own_gpu_quad_kf_mates(gpu_final_quad_matches);

#if ENABLE_QUAD_PROPAGATION
    if (have_last_hop) {
        gpu_adjacent_quad_history_.push_back(std::move(last_hop));
        while (gpu_adjacent_quad_history_.size() > QUAD_PROPAGATION_HISTORY_MAX) {
            gpu_adjacent_quad_history_.pop_front();
        }
    }
#endif

    // print_GPU_temporal_quad_ambiguity_distribution();

    //> Optional:output the results to files
    // temporal_matches_engine_GPU->write_finalized_matches_to_file(stereo_key_frame_idx, stereo_current_frame_idx);

    //> Optional: get the timing statistics
    collect_temporal_GPU_times.push_back(temporal_GPU_times);
    temporal_matches_engine_GPU.reset();

    status_ = PipelineStatus::STATUS_GET_POSE_FROM_QUAD_PAIRS;
    send_control_to_main = false;
}

void Pipeline::get_Pose_From_Quad_Pairs()
{
    Ransac_Options opt;
    Ransac_State state;

    //> Pose is solved from every final quad, including keyframe mates with more than one match.
    const std::vector<Quad_for_Pose_Solution> quads_for_pose_solution =
        motion_tracker_engine->get_Quad_for_Pose_Solution_From_GPU_Matches(gpu_final_quad_matches, keyframe_stereo_edge_mates);
    std::cout << "Relative pose uses " << quads_for_pose_solution.size()
              << " quads (KF " << stereo_key_frame_idx << " -> CF " << stereo_current_frame_idx << ")" << std::endl;

#if WRITE_GT_REPROJECTION_MATLAB_FILE
    if (dataset_->has_gt_disparity()) {
        const Camera_Pose rel_pose_GT = utility_tool->get_Relative_Pose(keyframe.gt_camera_pose, current_frame.gt_camera_pose);
        const std::string reproj_csv = dataset_->get_output_path() + "/gt_reproj_cf" + std::to_string(stereo_current_frame_idx) + ".txt";
        motion_tracker_engine->save_GT_reprojection_table_for_matlab(rel_pose_GT, quads_for_pose_solution, opt, reproj_csv, stereo_current_frame_idx);
    }
#endif

    auto start_time_motion_tracker = std::chrono::high_resolution_clock::now();
    const bool pose_estimated = motion_tracker_engine->estimate_Relative_Pose_From_GPU_Quads(quads_for_pose_solution, opt, state);
    auto end_time_motion_tracker = std::chrono::high_resolution_clock::now();
    auto duration_motion_tracker = std::chrono::duration_cast<std::chrono::milliseconds>(end_time_motion_tracker - start_time_motion_tracker);
    timing_statistics_file << duration_motion_tracker.count() << "\n";

    if (quads_for_pose_solution.size() >= 3 && state.inlier_ratio < POSE_LOW_INLIER_RATIO) {
        Camera_Pose motion_guess;
        if (predict_kf_to_cf_from_constant_motion(motion_guess)) {
            std::cout << std::fixed << std::setprecision(4);
            std::cout << "Inlier ratio " << state.inlier_ratio << " is below " << POSE_LOW_INLIER_RATIO
                      << "; using constant motion as the pose guess" << std::endl;
            motion_tracker_engine->refine_Pose_From_Initial_Guess(motion_guess, quads_for_pose_solution, opt, state);
        } else {
            std::cout << "Inlier ratio " << state.inlier_ratio << " is below " << POSE_LOW_INLIER_RATIO
                      << " and there is no motion history yet" << std::endl;
        }
    }

    if (!pose_estimated || state.best_minimal_inlier_count < 2) {
        //> Soft-fail: hold the last world pose (or keyframe pose), then force-promote CF so tracking
        //  can restart against a fresh keyframe instead of aborting the whole VO run.
        LOG_WARNING("Relative pose failed (quads=" + std::to_string(quads_for_pose_solution.size()) + "); holding last pose and elevating current frame to a keyframe");
        if (!estimated_abs_poses.empty()) {
            current_frame.estimated_camera_pose = estimated_abs_poses.back().second;
        } 
        else {
            current_frame.estimated_camera_pose = keyframe.estimated_camera_pose;
        }
        relative_pose_key_to_current_ = Camera_Pose();
        num_of_current_inlier_matches_ = 0;
        save_Current_Estimated_Pose();

        Memory_clear_for_keyframe_stereo_left_constructor();
        set_Keyframe();
        gpu_final_quad_matches.clear();
        gpu_kf_stereo_mates_host_.clear();
        increment_Current_Stereo_Frame_Index();
        status_ = PipelineStatus::STATUS_IMG_PREPARATION;
        send_control_to_main = true;
        return;
    }

    //> RANSAC returns the keyframe-to-current pose: Gamma_cf = R * Gamma_kf + t
    //  Compose it with the world-to-camera keyframe pose so the estimated current frame pose is world-to-current
    relative_pose_key_to_current_ = state.best_pose_hypothesis;
    num_of_current_inlier_matches_ = state.best_minimal_inlier_count;
    current_frame.estimated_camera_pose = utility_tool->compose_World_Pose( keyframe.estimated_camera_pose, relative_pose_key_to_current_ );

    // relative_pose_key_to_current_.print_Camera_Pose("Estimated relative pose (keyframe -> current)");
    // current_frame.estimated_camera_pose.print_Camera_Pose("Estimated world pose of the current frame");
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Inliers: " << num_of_current_inlier_matches_ << " / " << quads_for_pose_solution.size()
              << " (ratio = " << state.inlier_ratio << ")" << std::endl;

    if (dataset_->has_gt_poses()) {
        //> Keyframe -> current relative pose error
        const Camera_Pose rel_pose_GT = utility_tool->get_Relative_Pose(keyframe.gt_camera_pose, current_frame.gt_camera_pose);
        const double rot_err = utility_tool->evaluate_Relative_Rotation_Accuracy(relative_pose_key_to_current_, rel_pose_GT);
        const double trans_err = utility_tool->evaluate_Relative_Translation_Accuracy(relative_pose_key_to_current_, rel_pose_GT);
        std::cout << "Relative rotation error (KF->CF): "    << rot_err   << " degrees" << std::endl;
        std::cout << "Relative translation error (KF->CF): " << trans_err << " meters"  << std::endl;

        //> First frame -> current relative pose error (estimated world pose vs GT relative to frame 0)
        const Camera_Pose rel_pose_first_to_cf_GT = utility_tool->get_Relative_Pose(first_frame_gt_camera_pose_, current_frame.gt_camera_pose);
        //> estimated_camera_pose is already world-to-current with the first frame which is the world origin
        const double rot_err_first = utility_tool->evaluate_Relative_Rotation_Accuracy( current_frame.estimated_camera_pose, rel_pose_first_to_cf_GT );
        const double trans_err_first = utility_tool->evaluate_Relative_Translation_Accuracy( current_frame.estimated_camera_pose, rel_pose_first_to_cf_GT );
        std::cout << "Relative rotation error (frame0 -> CF): "    << rot_err_first   << " degrees" << std::endl;
        std::cout << "Relative translation error (frame0 -> CF): " << trans_err_first << " meters"  << std::endl;
    }

    //> The posed adjacent hop contributes only its inliers to the next chain. The newest hop stays the full temporal-matcher set.
    retain_inlier_quads_on_gpu_snapshot(stereo_key_frame_idx, stereo_current_frame_idx, gpu_final_quad_matches, state.inlier_indices);

    save_Current_Estimated_Pose();

    status_ = PipelineStatus::STATUS_KEYFRAME_DECISION;
    send_control_to_main = false;
}

void Pipeline::make_Keyframe_Decision()
{
    Keyframe_Criteria criteria;

    //> Rotation of the keyframe-to-current pose. translation_degree stays unused (see Keyframe_Criteria).
    const double rot_deg = utility_tool->evaluate_Relative_Rotation_Accuracy(relative_pose_key_to_current_, Camera_Pose());
    const bool b_motion_criteria_met = rot_deg > criteria.rotation_degree;

    //> The first track that keeps the current keyframe records the inlier baseline.
    //  Later frames promote a keyframe when support falls below the configured fraction of that baseline.
    const bool b_establishing_inlier_baseline = (num_of_initial_inlier_matches_ == 0);
    double inlier_ratio = 1.0;
    bool b_feature_tracking_quality_criteria_met = false;
    if (!b_establishing_inlier_baseline) {
        inlier_ratio = static_cast<double>(num_of_current_inlier_matches_) / static_cast<double>(num_of_initial_inlier_matches_);
        b_feature_tracking_quality_criteria_met = inlier_ratio < criteria.ratio_current_inlier_matches_over_initial_inlier_matches_rel;
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Keyframe decision (KF " << stereo_key_frame_idx << " -> CF " << stereo_current_frame_idx << ")\n"
              << "  rotation: " << rot_deg << " deg (promote above " << criteria.rotation_degree << " deg)\n";
    if (!b_establishing_inlier_baseline) {
        std::cout << "  inlier ratio: " << inlier_ratio << " (" << num_of_current_inlier_matches_ << " / " << num_of_initial_inlier_matches_
                  << ", promote below " << criteria.ratio_current_inlier_matches_over_initial_inlier_matches_rel << ")\n";
    }

    if (b_motion_criteria_met || b_feature_tracking_quality_criteria_met) {
        LOG_INFO("Elevating current frame " + std::to_string(stereo_current_frame_idx) + " to a keyframe");
        Memory_clear_for_keyframe_stereo_left_constructor();
        set_Keyframe();
    }
    else {
        if (b_establishing_inlier_baseline) {
            num_of_initial_inlier_matches_ = num_of_current_inlier_matches_;
            std::cout << "  inlier baseline recorded: " << num_of_initial_inlier_matches_ << "\n";
        }
        std::cout << "Retaining keyframe " << stereo_key_frame_idx << std::endl;
#if ENABLE_QUAD_PROPAGATION
        stash_current_frame_gpu_for_propagation();
#else
        release_Current_Frame_GPU_Resources();
#endif
    }

    gpu_final_quad_matches.clear();
    gpu_kf_stereo_mates_host_.clear();

    increment_Current_Stereo_Frame_Index();
    status_ = PipelineStatus::STATUS_IMG_PREPARATION;
    send_control_to_main = true;
}

void Pipeline::adopt_Current_Frame_as_Keyframe_GPU()
{
    auto adopt = [](auto *&kf_ptr, auto *&cf_ptr) {
        if (kf_ptr != nullptr && kf_ptr != cf_ptr) {
            cudacheck_noexcept(cudaFree(kf_ptr));
        }
        kf_ptr = cf_ptr;
        cf_ptr = nullptr;
    };
    adopt(d_kf_stereo_matches, d_cf_stereo_matches);
    adopt(d_kf_left_patches, d_cf_left_patches);
    adopt(d_kf_right_patches, d_cf_right_patches);
    adopt(d_kf_left_sift_descriptors, d_cf_left_sift_descriptors);

    num_of_kf_stereo_matches = num_of_cf_stereo_matches;
    num_of_cf_stereo_matches = 0;
}

void Pipeline::release_Current_Frame_GPU_Resources()
{
    auto release = [](auto *&cf_ptr, auto *kf_ptr) {
        if (cf_ptr != nullptr && cf_ptr != kf_ptr) {
            cudacheck_noexcept(cudaFree(cf_ptr));
        }
        cf_ptr = nullptr;
    };
    release(d_cf_stereo_matches, d_kf_stereo_matches);
    release(d_cf_left_patches, d_kf_left_patches);
    release(d_cf_right_patches, d_kf_right_patches);
    release(d_cf_left_sift_descriptors, d_kf_left_sift_descriptors);
    num_of_cf_stereo_matches = 0;

    //> Keyframe textures stay owned by keyframe_prepare_for_GPU_engine.
    prepare_for_GPU_engine.reset();
    left_cf_img_texture_ = {nullptr, 0};
    right_cf_img_texture_ = {nullptr, 0};

    current_frame = StereoFrame();
    current_frame_stereo_edge_mates.clear();
    current_frame_stereo_left_constructor.clean_up_vector_data_structures();
}

void Pipeline::Print_Stereo_Matches_Metrics_Statistics()
{
    stereo_matches_engine->Stereo_Matches_Metrics_Statistics(all_stereo_matches_metrics);
}

void Pipeline::Print_Temporal_Matches_Metrics_Statistics()
{
    temporal_matches_engine->Temporal_Matches_Metrics_Statistics(all_temporal_matches_metrics);
}

//> A simple filter that if one edge on KF matches more than TEMPORAL_MAX_CF_EDGES_PER_KF_EDGE CF edges, 
//  drop all of its quads since this is too ambiguous (also this could lower the inlier ratio)
bool Pipeline::predict_kf_to_cf_from_constant_motion(Camera_Pose &kf_to_cf) const
{
    if (estimated_abs_poses.size() < 2) {
        return false;
    }
    const Camera_Pose &pose_prev = estimated_abs_poses[estimated_abs_poses.size() - 2].second;
    const Camera_Pose &pose_last = estimated_abs_poses.back().second;
    const Camera_Pose step = utility_tool->get_Relative_Pose(pose_prev, pose_last);
    const Camera_Pose predicted_world = utility_tool->compose_World_Pose(pose_last, step);
    kf_to_cf = utility_tool->get_Relative_Pose(keyframe.estimated_camera_pose, predicted_world);
    return true;
}

void Pipeline::discard_ambiguous_gpu_quads(std::vector<Temporal_Refined_Quad_Match> &quads) const
{
    std::unordered_map<int, std::unordered_set<int>> cf_edges_per_kf;
    cf_edges_per_kf.reserve(quads.size());
    for (const auto &quad : quads) {
        if (quad.kf_mate_idx < 0) {
            continue;
        }
        cf_edges_per_kf[quad.kf_mate_idx].insert(quad.cf_mate_idx);
    }

    std::unordered_set<int> ambiguous_kf_edges;
    for (const auto &entry : cf_edges_per_kf) {
        if (static_cast<int>(entry.second.size()) >= TEMPORAL_MAX_CF_EDGES_PER_KF_EDGE) {
            ambiguous_kf_edges.insert(entry.first);
        }
    }

    const size_t quads_before = quads.size();
    if (!ambiguous_kf_edges.empty()) {
        quads.erase(std::remove_if(quads.begin(), quads.end(),
            [&ambiguous_kf_edges](const Temporal_Refined_Quad_Match &quad) {
                return ambiguous_kf_edges.count(quad.kf_mate_idx) > 0;
            }), quads.end());
    }
    std::cout << "Ambiguous KF edges removed: " << ambiguous_kf_edges.size()
              << " (quads " << quads_before << " -> " << quads.size()
              << ", threshold " << TEMPORAL_MAX_CF_EDGES_PER_KF_EDGE << " CF edges per KF edge)" << std::endl;
}

std::vector<Temporal_Refined_Quad_Match> Pipeline::chain_gpu_quads_one_hop(
    const std::vector<Temporal_Refined_Quad_Match> &source_to_bridge,
    const std::vector<Temporal_Refined_Quad_Match> &bridge_to_dest) const
{
    std::unordered_map<int, std::vector<const Temporal_Refined_Quad_Match *>> dest_by_bridge;
    dest_by_bridge.reserve(bridge_to_dest.size());
    for (const auto &quad : bridge_to_dest) {
        dest_by_bridge[quad.kf_mate_idx].push_back(&quad);
    }

    std::vector<Temporal_Refined_Quad_Match> chained;
    std::unordered_set<uint64_t> seen;
    chained.reserve(source_to_bridge.size());
    for (const auto &src : source_to_bridge) {
        const auto found = dest_by_bridge.find(src.cf_mate_idx);
        if (found == dest_by_bridge.end()) {
            continue;
        }
        for (const Temporal_Refined_Quad_Match *dst : found->second) {
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(src.kf_mate_idx)) << 32)
                                 | static_cast<uint32_t>(dst->cf_mate_idx);
            if (!seen.insert(key).second) {
                continue;
            }
            Temporal_Refined_Quad_Match quad = *dst;
            quad.kf_mate_idx = src.kf_mate_idx;
            quad.kf_stereo_mate = src.kf_stereo_mate;
            chained.push_back(quad);
        }
    }
    return chained;
}

Pipeline::GpuAdjacentQuadSnapshot Pipeline::make_gpu_adjacent_quad_snapshot(
    size_t src_frame_idx, size_t dst_frame_idx, const std::vector<Temporal_Refined_Quad_Match> &quads) const
{
    GpuAdjacentQuadSnapshot snap;
    snap.src_frame_idx = src_frame_idx;
    snap.dst_frame_idx = dst_frame_idx;
    snap.src_mates.reserve(quads.size());
    snap.quads.reserve(quads.size());
    std::unordered_map<int, size_t> mate_index;
    mate_index.reserve(quads.size());
    for (const auto &quad : quads) {
        Temporal_Refined_Quad_Match copy = quad;
        copy.kf_stereo_mate = nullptr;
        if (quad.kf_stereo_mate != nullptr && mate_index.find(quad.kf_mate_idx) == mate_index.end()) {
            snap.src_mates.push_back(*quad.kf_stereo_mate);
            mate_index.emplace(quad.kf_mate_idx, snap.src_mates.size() - 1);
        }
        snap.quads.push_back(copy);
    }
    for (auto &quad : snap.quads) {
        const auto it = mate_index.find(quad.kf_mate_idx);
        if (it != mate_index.end()) {
            quad.kf_stereo_mate = &snap.src_mates[it->second];
        }
    }
    return snap;
}

void Pipeline::push_gpu_adjacent_quad_snapshot(
    size_t src_frame_idx, size_t dst_frame_idx, const std::vector<Temporal_Refined_Quad_Match> &quads)
{
    gpu_adjacent_quad_history_.push_back(make_gpu_adjacent_quad_snapshot(src_frame_idx, dst_frame_idx, quads));
    while (gpu_adjacent_quad_history_.size() > QUAD_PROPAGATION_HISTORY_MAX) {
        gpu_adjacent_quad_history_.pop_front();
    }
}

void Pipeline::retain_inlier_quads_on_gpu_snapshot(
    size_t src_frame_idx, size_t dst_frame_idx,
    const std::vector<Temporal_Refined_Quad_Match> &pose_quads,
    const std::vector<size_t> &inlier_indices)
{
    if (inlier_indices.empty()) {
        return;
    }
    GpuAdjacentQuadSnapshot *snap = nullptr;
    for (auto &candidate : gpu_adjacent_quad_history_) {
        if (candidate.src_frame_idx == src_frame_idx && candidate.dst_frame_idx == dst_frame_idx) {
            snap = &candidate;
            break;
        }
    }
    if (snap == nullptr) {
        return;
    }

    std::unordered_set<uint64_t> inlier_keys;
    inlier_keys.reserve(inlier_indices.size());
    for (size_t idx : inlier_indices) {
        if (idx >= pose_quads.size()) {
            continue;
        }
        const auto &quad = pose_quads[idx];
        inlier_keys.insert((static_cast<uint64_t>(static_cast<uint32_t>(quad.kf_mate_idx)) << 32)
                           | static_cast<uint32_t>(quad.cf_mate_idx));
    }

    std::vector<Temporal_Refined_Quad_Match> kept;
    kept.reserve(inlier_keys.size());
    for (const auto &quad : snap->quads) {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(quad.kf_mate_idx)) << 32)
                             | static_cast<uint32_t>(quad.cf_mate_idx);
        if (inlier_keys.count(key) > 0) {
            kept.push_back(quad);
        }
    }
    const size_t before = snap->quads.size();
    snap->quads = std::move(kept);
    std::cout << "GPU quad propagation: hop " << src_frame_idx << "->" << dst_frame_idx
              << " kept " << snap->quads.size() << " / " << before << " inlier quads for later chaining" << std::endl;
}

const Pipeline::GpuAdjacentQuadSnapshot *Pipeline::find_gpu_adjacent_snapshot(size_t src_frame_idx, size_t dst_frame_idx) const
{
    for (const auto &snap : gpu_adjacent_quad_history_) {
        if (snap.src_frame_idx == src_frame_idx && snap.dst_frame_idx == dst_frame_idx) {
            return &snap;
        }
    }
    return nullptr;
}

bool Pipeline::try_chain_gpu_quads(
    size_t src_frame_idx, size_t dst_frame_idx, const GpuAdjacentQuadSnapshot &last_hop,
    std::vector<Temporal_Refined_Quad_Match> &chained) const
{
    chained.clear();
    if (dst_frame_idx <= src_frame_idx + 1 || last_hop.src_frame_idx != dst_frame_idx - 1 || last_hop.dst_frame_idx != dst_frame_idx) {
        return false;
    }

    std::vector<const GpuAdjacentQuadSnapshot *> hops;
    hops.reserve(dst_frame_idx - src_frame_idx);
    for (size_t frame = src_frame_idx; frame + 1 < dst_frame_idx; ++frame) {
        const GpuAdjacentQuadSnapshot *hop = find_gpu_adjacent_snapshot(frame, frame + 1);
        if (hop == nullptr) {
            LOG_WARNING("GPU quad propagation missing hop " + std::to_string(frame) + "->" + std::to_string(frame + 1));
            return false;
        }
        hops.push_back(hop);
    }

    //> Earlier hops are reduced to pose inliers once that pair's relative pose has been estimated.
    //  The last hop is the temporal-matcher output and is still the full quad set.
    std::vector<Temporal_Refined_Quad_Match> acc = hops.front()->quads;
    for (size_t i = 1; i < hops.size(); ++i) {
        acc = chain_gpu_quads_one_hop(acc, hops[i]->quads);
    }
    acc = chain_gpu_quads_one_hop(acc, last_hop.quads);
    if (acc.empty()) {
        LOG_WARNING("GPU quad propagation produced no chained quads for " + std::to_string(src_frame_idx) + "->" + std::to_string(dst_frame_idx));
        return false;
    }
    chained = std::move(acc);
    return true;
}

void Pipeline::own_gpu_quad_kf_mates(std::vector<Temporal_Refined_Quad_Match> &quads)
{
    gpu_kf_stereo_mates_host_.clear();
    gpu_kf_stereo_mates_host_.reserve(quads.size());
    std::unordered_map<int, size_t> mate_index;
    mate_index.reserve(quads.size());
    for (auto &quad : quads) {
        if (quad.kf_stereo_mate == nullptr) {
            continue;
        }
        const auto it = mate_index.find(quad.kf_mate_idx);
        if (it == mate_index.end()) {
            gpu_kf_stereo_mates_host_.push_back(*quad.kf_stereo_mate);
            const size_t host_idx = gpu_kf_stereo_mates_host_.size() - 1;
            mate_index.emplace(quad.kf_mate_idx, host_idx);
            quad.kf_stereo_mate = &gpu_kf_stereo_mates_host_[host_idx];
        } else {
            quad.kf_stereo_mate = &gpu_kf_stereo_mates_host_[it->second];
        }
    }
}

void Pipeline::release_previous_frame_gpu_for_propagation()
{
    auto release = [](auto *&ptr, auto *keyframe_ptr) {
        if (ptr != nullptr && ptr != keyframe_ptr) {
            cudacheck_noexcept(cudaFree(ptr));
        }
        ptr = nullptr;
    };
    release(previous_frame_gpu_.d_matches,       d_kf_stereo_matches);
    release(previous_frame_gpu_.d_left_patches,  d_kf_left_patches);
    release(previous_frame_gpu_.d_right_patches, d_kf_right_patches);
    release(previous_frame_gpu_.d_left_sift,     d_kf_left_sift_descriptors);
    previous_frame_gpu_.texture_owner.reset();
    previous_frame_gpu_.left_tex = {nullptr, 0};
    previous_frame_gpu_.right_tex = {nullptr, 0};
    previous_frame_gpu_.num_matches = 0;
    previous_frame_gpu_.frame_idx = 0;
    previous_frame_gpu_.valid = false;
}

void Pipeline::stash_current_frame_gpu_for_propagation()
{
    release_previous_frame_gpu_for_propagation();
    previous_frame_gpu_.frame_idx = stereo_current_frame_idx;
    previous_frame_gpu_.num_matches = num_of_cf_stereo_matches;
    previous_frame_gpu_.d_matches = d_cf_stereo_matches;
    previous_frame_gpu_.d_left_patches = d_cf_left_patches;
    previous_frame_gpu_.d_right_patches = d_cf_right_patches;
    previous_frame_gpu_.d_left_sift = d_cf_left_sift_descriptors;
    previous_frame_gpu_.texture_owner = std::move(prepare_for_GPU_engine);
    previous_frame_gpu_.left_tex = left_cf_img_texture_;
    previous_frame_gpu_.right_tex = right_cf_img_texture_;
    d_cf_stereo_matches = nullptr;
    d_cf_left_patches = nullptr;
    d_cf_right_patches = nullptr;
    d_cf_left_sift_descriptors = nullptr;
    num_of_cf_stereo_matches = 0;
    left_cf_img_texture_ = {nullptr, 0};
    right_cf_img_texture_ = {nullptr, 0};
    previous_frame_gpu_.valid = previous_frame_gpu_.d_matches != nullptr
        && previous_frame_gpu_.num_matches > 0
        && previous_frame_gpu_.left_tex.texObj != 0
        && previous_frame_gpu_.right_tex.texObj != 0;

    current_frame = StereoFrame();
    current_frame_stereo_edge_mates.clear();
    current_frame_stereo_left_constructor.clean_up_vector_data_structures();
}

const Pipeline::AdjacentQuadSnapshot *Pipeline::find_adjacent_snapshot(size_t kf_frame, size_t cf_frame) const
{
    for (const auto &s : adjacent_quad_history_)
    {
        if (s.kf_frame_idx == kf_frame && s.cf_frame_idx == cf_frame)
            return &s;
    }
    return nullptr;
}

void Pipeline::push_adjacent_veridical_snapshot()
{
    AdjacentQuadSnapshot snap;
    snap.kf_frame_idx = stereo_key_frame_idx;
    snap.cf_frame_idx = stereo_current_frame_idx;
    snap.kf_stereo_mates = keyframe_stereo_edge_mates;
    snap.cf_stereo_mates = current_frame_stereo_edge_mates;
    snap.quads = temporal_quads_by_kf;
    for (auto &kvq : snap.quads)
    {
        ptrdiff_t ki = kvq.KF_stereo_mate - keyframe_stereo_edge_mates.data();
        if (ki >= 0 && ki < static_cast<ptrdiff_t>(keyframe_stereo_edge_mates.size()))
            kvq.KF_stereo_mate = snap.kf_stereo_mates.data() + ki;
    }
    adjacent_quad_history_.push_back(std::move(snap));
    while (adjacent_quad_history_.size() > QUAD_PROPAGATION_HISTORY_MAX)
        adjacent_quad_history_.pop_front();
}

bool Pipeline::try_propagate_multihop_veridical_quads()
{
#if !ENABLE_QUAD_PROPAGATION
    return false;
#else
    //> Propagation only intersects adjacent quad chains by stereo-mate index
    const size_t gap = stereo_current_frame_idx - stereo_key_frame_idx;
    if (gap <= 1)
        return false;

    std::vector<const AdjacentQuadSnapshot *> chain;
    chain.reserve(gap);
    for (size_t f = stereo_key_frame_idx; f < stereo_current_frame_idx; ++f)
    {
        const AdjacentQuadSnapshot *s = find_adjacent_snapshot(f, f + 1);
        if (!s)
            return false;
        chain.push_back(s);
    }

    std::vector<KF_Temporal_Edge_Quads> acc = chain[0]->quads;

    for (size_t i = 1; i < chain.size(); ++i)
    {
        std::vector<KF_Temporal_Edge_Quads> next_out;
        Temporal_Matches::propagate_veridical_quads_one_hop(
            acc,
            chain[0]->kf_stereo_mates,
            chain[i]->kf_stereo_mates,
            chain[i]->quads,
            chain[i]->cf_stereo_mates,
            next_out);
        acc = std::move(next_out);
    }

    if (acc.empty())
        return false;

    temporal_quads_by_kf = std::move(acc);

    for (auto &kvq : temporal_quads_by_kf)
    {
        if (!kvq.KF_stereo_mate)
            continue;
        ptrdiff_t ki = kvq.KF_stereo_mate - chain[0]->kf_stereo_mates.data();
        if (ki >= 0 && ki < static_cast<ptrdiff_t>(keyframe_stereo_edge_mates.size()))
            kvq.KF_stereo_mate = keyframe_stereo_edge_mates.data() + ki;
    }

    size_t total_v = 0;
    for (const auto &k : temporal_quads_by_kf)
        total_v += k.veridical_quads.size();
    std::cout << "Quad propagation (" << stereo_key_frame_idx << "->" << stereo_current_frame_idx << "): "
              << temporal_quads_by_kf.size() << " KF groups, " << total_v << " chained veridical quads" << std::endl;

    return true;
#endif
}

//> Destructor
Pipeline::~Pipeline()
{
    release_previous_frame_gpu_for_propagation();

    //> Texture memory is owned/released by Prepare_For_GPU_Pipeline instances.
    left_kf_img_texture_ = {nullptr, 0};
    right_kf_img_texture_ = {nullptr, 0};
    left_cf_img_texture_ = {nullptr, 0};
    right_cf_img_texture_ = {nullptr, 0};
    
    //> free GPU memory
    auto* released_kf_stereo_matches = d_kf_stereo_matches;
    if (released_kf_stereo_matches != nullptr) {
        cudacheck_noexcept( cudaFree(d_kf_stereo_matches) );
        d_kf_stereo_matches = nullptr;
    }
    if (d_cf_stereo_matches != nullptr && d_cf_stereo_matches != released_kf_stereo_matches) {
        cudacheck_noexcept( cudaFree(d_cf_stereo_matches) );
        d_cf_stereo_matches = nullptr;
    }
    d_cf_stereo_matches = nullptr;

    auto* released_kf_left_patches = d_kf_left_patches;
    if (released_kf_left_patches != nullptr) {
        cudacheck_noexcept( cudaFree(d_kf_left_patches) );
        d_kf_left_patches = nullptr;
    }
    if (d_cf_left_patches != nullptr && d_cf_left_patches != released_kf_left_patches) {
        cudacheck_noexcept( cudaFree(d_cf_left_patches) );
        d_cf_left_patches = nullptr;
    }
    d_cf_left_patches = nullptr;

    auto* released_kf_right_patches = d_kf_right_patches;
    if (released_kf_right_patches != nullptr) {
        cudacheck_noexcept( cudaFree(d_kf_right_patches) );
        d_kf_right_patches = nullptr;
    }
    if (d_cf_right_patches != nullptr && d_cf_right_patches != released_kf_right_patches) {
        cudacheck_noexcept( cudaFree(d_cf_right_patches) );
        d_cf_right_patches = nullptr;
    }
    d_cf_right_patches = nullptr;

    auto* released_kf_left_sift_descriptors = d_kf_left_sift_descriptors;
    if (released_kf_left_sift_descriptors != nullptr) {
        cudacheck_noexcept( cudaFree(d_kf_left_sift_descriptors) );
        d_kf_left_sift_descriptors = nullptr;
    }
    if (d_cf_left_sift_descriptors != nullptr && d_cf_left_sift_descriptors != released_kf_left_sift_descriptors) {
        cudacheck_noexcept( cudaFree(d_cf_left_sift_descriptors) );
        d_cf_left_sift_descriptors = nullptr;
    }
    d_cf_left_sift_descriptors = nullptr;

    timing_statistics_file.close();
    stereo_matches_timing_statistics_file.close();
    temporal_matches_timing_statistics_file.close();
}

//> Deprecated functions: CPU-based stereo and temporal matching pipelines
void Pipeline::get_Stereo_Edge_Correspondences()
{
    //> Set the stereo left constructor
    set_Stereo_Left_Constructor();
    Timing_Statistics stereo_timing_statistics;

    //> For each left edge, get the corresponding GT location (not right edge) on the right image, and the triangulated 3D point in the left camera coordinate
    //> For dataset without GT, we still need these functions to set up `current_frame_stereo_left_constructor` but we will not use the GT locations
    stereo_matches_engine->Find_Stereo_GT_Locations(dataset_, current_frame.left_disparity_map, current_frame, current_frame_stereo_left_constructor, true);
    //> Construct a GT stereo edge pool
    stereo_matches_engine->get_Stereo_Edge_GT_Pairs(dataset_, current_frame, current_frame_stereo_left_constructor, true);

    //> construct stereo edge correspondences for the current_frame
    Frame_Evaluation_Metrics metrics = stereo_matches_engine->get_Stereo_Edge_Pairs(dataset_, current_frame_stereo_left_constructor, stereo_current_frame_idx, stereo_timing_statistics);
    //> Only accumulate evaluation metrics when GT is available
    if (dataset_->has_gt_disparity()) {
        all_stereo_matches_metrics.push_back(metrics);
    }

    //> Finalize the stereo edge pairs for the current_frame
    stereo_matches_engine->finalize_stereo_edge_mates(current_frame_stereo_left_constructor, current_frame_stereo_edge_mates);

    //> write stereo matching timings to a file
    stereo_matches_engine->write_timings_to_file(stereo_matches_timing_statistics_file, stereo_timing_statistics);
    timing_statistics_file << stereo_timing_statistics.total_time << " ";

    // stereo_matches_engine->write_finalized_stereo_edge_pairs_to_file(dataset_, current_frame_stereo_edge_mates, stereo_current_frame_idx);

    //> If the current frame is the first frame, make current frame the keyframe
    if (get_Current_Frame_Index() == 0)
    {
        //> The pose of the first frame is the identity pose in the world frame
        current_frame.estimated_camera_pose = Camera_Pose(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
        first_frame_gt_camera_pose_ = current_frame.gt_camera_pose;
        save_Current_Estimated_Pose();

        set_Keyframe();
        increment_Current_Stereo_Frame_Index();
        status_ = PipelineStatus::STATUS_IMG_PREPARATION;
        send_control_to_main = true;
    }
    else
    {
        //> Shift to the next status
        status_ = PipelineStatus::STATUS_GET_TEMPORAL_EDGE_CORRESPONDENCES;
        send_control_to_main = false;
    }
}

void Pipeline::get_Temporal_Edge_Correspondences()
{
    std::cout << "Finding the termpoal edge correspondences (" << stereo_key_frame_idx << "->" << stereo_current_frame_idx << ")" << std::endl;
    temporal_quads_by_kf.clear();
    temporal_quads_by_kf.shrink_to_fit();

    //> Reset spatial grids so they contain only the current frame's edges (otherwise candidates accumulate across frames and memory explodes)
    reset_spatial_grids();
    Timing_Statistics temporal_timing_statistics;

    //> construct spatial grids for the current stereo edge mates
    temporal_matches_engine->add_edges_to_spatial_grid(current_frame_stereo_edge_mates, left_spatial_grids, right_spatial_grids);

    bool used_chained_veridical_quads = false;
#if ENABLE_QUAD_PROPAGATION
    if (stereo_current_frame_idx > stereo_key_frame_idx + 1)
        used_chained_veridical_quads = try_propagate_multihop_veridical_quads();
#endif

    //> `temporal_quads_by_kf` is a struct that stores quads from KF stereo edge pairs
    //> One KF stereo edge pair could pair up with multiple veridical CF stereo edge pairs.
    //> `build_Veridical_Quads` fills veridical quads when reference disparity GT exists; otherwise it still runs and seeds one
    //> `KF_Temporal_Edge_Quads` per KF stereo mate (see Temporal_Matches::build_Veridical_Quads).
    if (!used_chained_veridical_quads)
        temporal_matches_engine->build_Veridical_Quads(temporal_quads_by_kf, keyframe_stereo_edge_mates, current_frame_stereo_edge_mates, keyframe_stereo_left_constructor, current_frame_stereo_left_constructor, left_spatial_grids, right_spatial_grids);

    //> Store adjacent quads for multi-hop propagation
    if (!used_chained_veridical_quads && stereo_current_frame_idx == stereo_key_frame_idx + 1)
        push_adjacent_veridical_snapshot();

    //> Quad-centric pipeline: build veridical quads, apply filters, optionally convert to temporal pairs for backward compatibility
    Frame_Evaluation_Metrics metrics = temporal_matches_engine->get_Temporal_Edge_Pairs_from_Quads(
        temporal_quads_by_kf,
        keyframe_stereo_edge_mates,
        current_frame_stereo_edge_mates,
        left_spatial_grids, right_spatial_grids,
        keyframe_stereo_left_constructor, current_frame_stereo_left_constructor,
        keyframe, current_frame,
        stereo_key_frame_idx, stereo_current_frame_idx, temporal_timing_statistics);
    //> Only accumulate temporal evaluation metrics when GT disparity is available
    if (dataset_->has_gt_disparity())
        all_temporal_matches_metrics.push_back(metrics);

    //> for testing
    // std::vector<Quad_for_Pose_Solution> quads_for_pose_solution = motion_tracker_engine->get_Quad_for_Pose_Solution(temporal_quads_by_kf);
    // motion_tracker_engine->save_Quad_for_Pose_Solution_to_File(*dataset_, temporal_quads_by_kf, quads_for_pose_solution, "rank_ordered_quads_for_pose_solution");

    //> write quads to a file
    // temporal_matches_engine->write_quads_to_file(temporal_quads_by_kf, stereo_key_frame_idx, stereo_current_frame_idx);

    // temporal_matches_engine->test_Constraints_from_Two_Oriented_Points( temporal_quads_by_kf, stereo_key_frame_idx, stereo_current_frame_idx);

    // timing_statistics_file << temporal_timing_statistics.total_time << " ";
    // temporal_matches_engine->write_timings_to_file(temporal_matches_timing_statistics_file, temporal_timing_statistics);

    status_ = PipelineStatus::STATUS_GET_POSE_FROM_QUAD_PAIRS;
    send_control_to_main = false;
}



#endif