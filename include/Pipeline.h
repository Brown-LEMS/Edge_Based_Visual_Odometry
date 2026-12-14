#ifndef PIPELINE_H
#define PIPELINE_H

#include <deque>
#include <opencv2/features2d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/xfeatures2d.hpp>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "Dataset.h"
#include "Stereo_Iterator.h"
#include "toed/cpu_toed.hpp"
#include "definitions.h"
#include "utility.h"
#include "MotionTracker.h"
#include "Stereo_Matches.h"
#include "Temporal_Matches.h"

#include "prepare_for_GPU.h"
#include "Stereo_Matches_GPU.h"
#include "Temporal_Matches_GPU.h"

//> status of the visual odometry pipeline
enum class PipelineStatus
{
    STATUS_IMG_PREPARATION,
    STATUS_GET_STEREO_EDGE_CORRESPONDENCES,
    STATUS_GET_TEMPORAL_EDGE_CORRESPONDENCES,
    STATUS_TRACK_CAMERA_MOTION,
    STATUS_GET_POSE_FROM_QUAD_PAIRS,
    STATUS_KEYFRAME_DECISION,
    STATUS_SYSTEM_EXIT
};

//> Keyframe decision criteria
struct Keyframe_Criteria {

    //> motion-based criteria
    double rotation_degree = 10; //> in degrees

    //> feature-tracking quality criteria
    double ratio_current_inlier_matches_over_initial_inlier_matches_rel = 0.5;
};

class Pipeline
{

public:
    // EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    typedef std::shared_ptr<Pipeline> Ptr;

    //> Constructor
    Pipeline(Dataset::Ptr dataset);

    //> Destructor
    ~Pipeline();

    //> When new frame is created, jump to the pipeline status
    bool Add_Stereo_Frame();

    void prepare_Stereo_Images();

    //> Multi-core CPU version
    void get_Stereo_Edge_Correspondences();
    void get_Temporal_Edge_Correspondences();

    //> GPU version
    void get_Stereo_Edge_Correspondences_GPU();
    void get_Temporal_Edge_Correspondences_GPU();

    void get_Pose_From_Quad_Pairs();
    void make_Keyframe_Decision();

    void Print_Stereo_Matches_Metrics_Statistics();
    void Print_Temporal_Matches_Metrics_Statistics();

    //> setters
    void set_Current_Stereo_Frame_Index(size_t frame_idx) { stereo_current_frame_idx = frame_idx; }
    void increment_Current_Stereo_Frame_Index() { stereo_current_frame_idx++; }

    //> get the pipeline status
    PipelineStatus get_Status() const { return status_; }
    size_t get_Keyframe_Index() const { return stereo_key_frame_idx; }
    size_t get_Current_Frame_Index() const { return stereo_current_frame_idx; }

    //> Print pipeline status
    std::string print_Status() const
    {
        if (status_ == PipelineStatus::STATUS_IMG_PREPARATION)
            return std::string("STATUS_IMG_PREPARATION");
        else if (status_ == PipelineStatus::STATUS_GET_STEREO_EDGE_CORRESPONDENCES)
            return std::string("STATUS_GET_STEREO_EDGE_CORRESPONDENCES");
        else if (status_ == PipelineStatus::STATUS_GET_TEMPORAL_EDGE_CORRESPONDENCES)
            return std::string("STATUS_GET_TEMPORAL_EDGE_CORRESPONDENCES");
        else if (status_ == PipelineStatus::STATUS_TRACK_CAMERA_MOTION)
            return std::string("STATUS_TRACK_CAMERA_MOTION");
        else if (status_ == PipelineStatus::STATUS_GET_POSE_FROM_QUAD_PAIRS)
            return std::string("STATUS_GET_POSE_FROM_QUAD_PAIRS");
        else if (status_ == PipelineStatus::STATUS_KEYFRAME_DECISION)
            return std::string("STATUS_KEYFRAME_DECISION");
        else if (status_ == PipelineStatus::STATUS_SYSTEM_EXIT)
            return std::string("STATUS_SYSTEM_EXIT");
        LOG_ERROR("[Developer Error] Need to apend status string in print_Status() function!");
        return std::string("STATUS_UNKNOWN");
    }

    //> Interact with the main function
    bool send_control_to_main = true;

    //> Stereo frames
    StereoFrame keyframe, current_frame;

    std::vector<Camera_Pose> estimated_poses;
    std::vector<Camera_Pose> cumulated_poses;

    void save_Current_Estimated_Pose() {
        estimated_abs_poses.push_back(std::make_pair(current_frame.timestamp, current_frame.estimated_camera_pose));
    }
    void save_KF_Estimated_Pose() {
        estimated_KF_abs_poses.push_back(std::make_pair(keyframe.timestamp, keyframe.estimated_camera_pose));
    }
    
    //> The estimated poses are stored as (timestamp, pose) in the world-to-rig convention.
    std::vector<std::pair<std::string, Camera_Pose>> get_Estimated_Poses() const { return estimated_abs_poses; }  
    std::vector<std::pair<std::string, Camera_Pose>> get_Estimated_KF_Poses() const { return estimated_KF_abs_poses; }
    Camera_Pose get_KF_abs_pose() const { return keyframe.estimated_camera_pose; }

    //> system exit message
    std::string system_exit_message;

    //> Record the timing statistics
    std::vector<Stereo_Matches_GPU_Timing_Statistics>   collect_stereo_GPU_times;
    std::vector<Temporal_Matches_GPU_Timing_Statistics> collect_temporal_GPU_times;

    //> for debugging purpose
    bool b_end_pipeline_for_debug = false;

    //> Images cached in the texture memory. This is allocated first when the stereo matching starts, and then reused for temporal matching.
    CUDA_Texture_Wrapper left_cf_img_texture_ = {nullptr, 0};
    CUDA_Texture_Wrapper right_cf_img_texture_ = {nullptr, 0};
    CUDA_Texture_Wrapper left_kf_img_texture_ = {nullptr, 0};
    CUDA_Texture_Wrapper right_kf_img_texture_ = {nullptr, 0};

    //> data pointers to the stereo matches from GPU
    Merged_Refined_Stereo_Match_GPU* d_cf_stereo_matches = nullptr;
    Merged_Refined_Stereo_Match_GPU* d_kf_stereo_matches = nullptr;

    //> data pointers to the precomputed stereo left edge patches and SIFT descriptors
    Precomputed_Edge_Patches_Photometry* d_cf_left_patches = nullptr;
    Precomputed_Edge_Patches_Photometry* d_cf_right_patches = nullptr;
    Precomputed_Edge_SIFT_Descriptor_GPU* d_cf_left_sift_descriptors = nullptr;
    Precomputed_Edge_Patches_Photometry* d_kf_left_patches = nullptr;
    Precomputed_Edge_Patches_Photometry* d_kf_right_patches = nullptr;
    Precomputed_Edge_SIFT_Descriptor_GPU* d_kf_left_sift_descriptors = nullptr;

    //> Number of stereo edge correspondences from GPU pipelines
    int num_of_kf_stereo_matches = 0;
    int num_of_cf_stereo_matches = 0;

private:
    size_t stereo_key_frame_idx;
    size_t stereo_current_frame_idx;

    //> Relative pose takes points in the keyframe camera into the current camera.
    //  Absolute poses stored on frames and in estimated_abs_poses are world-to-camera,
    //  with the first keyframe as the world origin.
    Camera_Pose relative_pose_key_to_current_;
    //> GT world-to-camera of the first stereo frame (world origin for trajectory evaluation).
    Camera_Pose first_frame_gt_camera_pose_;
    size_t num_of_initial_inlier_matches_ = 0;
    size_t num_of_current_inlier_matches_ = 0;

    void adopt_Current_Frame_as_Keyframe_GPU();
    void release_Current_Frame_GPU_Resources();
    SpatialGrid left_spatial_grids;
    SpatialGrid right_spatial_grids;

    //> Results
    std::vector<std::pair<std::string, Camera_Pose>> estimated_abs_poses;
    std::vector<std::pair<std::string, Camera_Pose>> estimated_KF_abs_poses;

    void reset_spatial_grids() { left_spatial_grids.reset(); right_spatial_grids.reset(); }
    void initialize_TOED_and_Spatial_Grids()
    {
        //> Set the image dimensions
        dataset_->set_left_height(current_frame.left_image_undistorted.rows);
        dataset_->set_left_width(current_frame.left_image_undistorted.cols);
        dataset_->set_right_height(current_frame.right_image_undistorted.rows);
        dataset_->set_right_width(current_frame.right_image_undistorted.cols);

        //> Initialize the third-order edge detector class pointer
        TOED_left = ThirdOrderEdgeDetectionCPU::Ptr(new ThirdOrderEdgeDetectionCPU(dataset_->get_left_height(), dataset_->get_left_width()));
        TOED_right = ThirdOrderEdgeDetectionCPU::Ptr(new ThirdOrderEdgeDetectionCPU(dataset_->get_right_height(), dataset_->get_right_width()));

        //> Initialize the spatial grids with a cell size of defined GRID_SIZE
        left_spatial_grids = SpatialGrid(dataset_->get_left_width(), dataset_->get_left_height(), GRID_SIZE);
        right_spatial_grids = SpatialGrid(dataset_->get_right_width(), dataset_->get_right_height(), GRID_SIZE);
    };

    void ProcessEdges(const cv::Mat &image, std::vector<Edge> &edges, bool is_left);

    void set_CF_Stereo_Matches_GPU_Pointers()
    {
        //> Set the stereo edge matches pointers from GPU
        d_cf_stereo_matches = stereo_matches_engine_GPU->d_merged_refined_matches;
        stereo_matches_engine_GPU->d_merged_refined_matches = nullptr;

        //> Borrow compact left descriptors/patches in final stereo-match order for the next temporal pass.
        d_cf_left_patches = stereo_matches_engine_GPU->d_final_left_patches;
        stereo_matches_engine_GPU->d_final_left_patches = nullptr;
        d_cf_right_patches = stereo_matches_engine_GPU->d_final_right_patches;
        stereo_matches_engine_GPU->d_final_right_patches = nullptr;
        d_cf_left_sift_descriptors = stereo_matches_engine_GPU->d_final_left_sift_descriptors;
        stereo_matches_engine_GPU->d_final_left_sift_descriptors = nullptr;

        //> Set the number of stereo edge correspondences from GPU
        num_of_cf_stereo_matches = stereo_matches_engine_GPU->h_match_count_passing_NCC_filter;

        //> CH Notes: If d_cf_left_sift_descriptor does not exist (the code does not produce d_final_left_sift_descriptors), 
        //  this block of code is a fallback so temporal GPU SIFT always has a valid "mat-ordered" left SIFT descriptors for CF.
        if (d_cf_left_sift_descriptors == nullptr && d_cf_stereo_matches != nullptr && num_of_cf_stereo_matches > 0) {
            LOG_WARNING("d_cf_left_sift_descriptors is nullptr; attempting to extract mat-ordered left SIFT descriptors from stereo matches");
            if (stereo_matches_engine_GPU->d_left_sift_descriptors != nullptr) {
                extract_mate_ordered_left_sift_pipeline(
                    DEVICE_ID,
                    d_cf_stereo_matches,
                    stereo_matches_engine_GPU->d_left_sift_descriptors,
                    num_of_cf_stereo_matches,
                    d_cf_left_sift_descriptors);
            }
            if (d_cf_left_sift_descriptors == nullptr && left_cf_img_texture_.texObj != 0) {
                const int cf_left_w = current_frame.left_image_undistorted.empty() ? (current_frame.left_image.cols) : (current_frame.left_image_undistorted.cols);
                const int cf_left_h = current_frame.left_image_undistorted.empty() ? (current_frame.left_image.rows) : (current_frame.left_image_undistorted.rows);
                precompute_mate_left_sift_from_texture_pipeline(
                    DEVICE_ID,
                    d_cf_stereo_matches,
                    left_cf_img_texture_.texObj,
                    cf_left_w, cf_left_h,
                    num_of_cf_stereo_matches,
                    d_cf_left_sift_descriptors);
            }
        }

        std::cout << "[CHECK] Number of stereo edge matches: " << num_of_cf_stereo_matches
                  << " (CF left SIFT " << (d_cf_left_sift_descriptors != nullptr ? "ready" : "missing") << ")"
                  << std::endl;
    }

    void set_Keyframe()
    {
        stereo_key_frame_idx = stereo_current_frame_idx;

        keyframe = current_frame;
        keyframe_stereo_edge_mates = current_frame_stereo_edge_mates;
        keyframe_stereo_left_constructor = current_frame_stereo_left_constructor;
        keyframe_stereo_left_constructor.stereo_frame = &keyframe;
        keyframe_stereo_left_constructor.left_disparity_map = keyframe.left_disparity_map;
        keyframe_stereo_left_constructor.right_disparity_map = keyframe.right_disparity_map;

        //> A new keyframe starts a new chain. Drop the bridge frame held for the previous keyframe.
        release_previous_frame_gpu_for_propagation();
        gpu_adjacent_quad_history_.clear();

        //> For GPU pipelines. adopt_ moves CF device buffers onto the keyframe and frees the previous keyframe buffers.
        keyframe_prepare_for_GPU_engine = prepare_for_GPU_engine;
        left_kf_img_texture_ = left_cf_img_texture_;
        right_kf_img_texture_ = right_cf_img_texture_;
        adopt_Current_Frame_as_Keyframe_GPU();

        //> The next frame tracked against this keyframe establishes a new inlier baseline.
        num_of_initial_inlier_matches_ = 0;
        num_of_current_inlier_matches_ = 0;
        save_KF_Estimated_Pose();

        //> reset current_frame
        current_frame = StereoFrame();
        current_frame_stereo_edge_mates.clear();
        current_frame_stereo_left_constructor.clean_up_vector_data_structures();
    }

    void set_Stereo_Left_Constructor()
    {
        current_frame_stereo_edge_mates.clear();
        current_frame_stereo_left_constructor.clean_up_vector_data_structures();
        current_frame_stereo_left_constructor.stereo_frame = &current_frame;
        current_frame_stereo_left_constructor.left_disparity_map = current_frame.left_disparity_map;
        current_frame_stereo_left_constructor.right_disparity_map = current_frame.right_disparity_map;
    }

    void Memory_clear_for_keyframe_stereo_left_constructor()
    {
        //> Clear and shrink keyframe edge patches
        keyframe_stereo_left_constructor.left_edge_patches.clear();
        keyframe_stereo_left_constructor.left_edge_patches.shrink_to_fit();

        //> Clear and shrink keyframe edge descriptors
        keyframe_stereo_left_constructor.left_edge_descriptors.clear();
        keyframe_stereo_left_constructor.left_edge_descriptors.shrink_to_fit();

        //> Clear and shrink keyframe matching clusters
        for (auto &cluster_list : keyframe_stereo_left_constructor.matching_edge_clusters)
        {
            cluster_list.edge_clusters.clear();
            cluster_list.edge_clusters.shrink_to_fit();
            cluster_list.refine_final_scores.clear();
            cluster_list.refine_confidences.clear();
            cluster_list.refine_validities.clear();
        }
        keyframe_stereo_left_constructor.matching_edge_clusters.clear();
        keyframe_stereo_left_constructor.matching_edge_clusters.shrink_to_fit();

        //> Clear and shrink keyframe veridical data
        keyframe_stereo_left_constructor.veridical_right_edges_indices.clear();
        keyframe_stereo_left_constructor.veridical_right_edges_indices.shrink_to_fit();
        keyframe_stereo_left_constructor.GT_locations_from_left_edges.clear();
        keyframe_stereo_left_constructor.GT_locations_from_left_edges.shrink_to_fit();
    }

    std::vector<int> count_gpu_quads_per_kf_mate( const std::vector<Temporal_Refined_Quad_Match> &matches, size_t num_kf_mates) const
    {
        std::vector<int> counts(num_kf_mates, 0);
        for (const auto &quad : matches) {
            if (quad.kf_mate_idx >= 0 && quad.kf_mate_idx < static_cast<int>(counts.size())) {
                ++counts[quad.kf_mate_idx];
            }
        }
        return counts;
    }

    std::vector<Temporal_Refined_Quad_Match> chain_gpu_quads_one_hop(
        const std::vector<Temporal_Refined_Quad_Match> &source_to_bridge,
        const std::vector<Temporal_Refined_Quad_Match> &bridge_to_dest) const;
    void discard_ambiguous_gpu_quads(std::vector<Temporal_Refined_Quad_Match> &quads) const;
    //> Predict KF->CF by repeating the last estimated world-frame step. Needs two previous poses.
    bool predict_kf_to_cf_from_constant_motion(Camera_Pose &kf_to_cf) const;

    //> Evaluations are enabled if the dataset has ground truth disparity maps
    std::vector<cv::Mat> left_ref_disparity_maps, right_ref_disparity_maps;
    std::vector<cv::Mat> left_occlusion_masks, right_occlusion_masks;

    //> Status of the Visual Odometry Pipeline
    PipelineStatus status_ = PipelineStatus::STATUS_IMG_PREPARATION;

    //> Stereo edge pairs constructor (processing stereo edge correspondences before finalizing the 1-1 stereo edge mapping)
    Stereo_Edge_Pairs keyframe_stereo_left_constructor;
    Stereo_Edge_Pairs current_frame_stereo_left_constructor;

    //> Final 1-1 stereo edge pairs for keyframe and current frame
    std::vector<final_stereo_edge_pair> keyframe_stereo_edge_mates;
    std::vector<final_stereo_edge_pair> current_frame_stereo_edge_mates;

    //> Final temporal quads by Keyframe
    std::vector<KF_Temporal_Edge_Quads> temporal_quads_by_kf;

    //> GPU temporal pipeline: finalized quads (refined CF geometry + KF mate snapshot), ranked by ambiguity
    std::vector<Temporal_Refined_Quad_Match> gpu_final_quad_matches;
    //> Owns KF mate snapshots referenced by gpu_final_quad_matches after the temporal GPU pipeline is reset.
    std::vector<Merged_Refined_Stereo_Match_GPU> gpu_kf_stereo_mates_host_;

    //> Rolling buffer of adjacent-frame veridical quads for intersecting chains (source -> ... -> dest).
    struct AdjacentQuadSnapshot
    {
        size_t kf_frame_idx = 0;
        size_t cf_frame_idx = 0;
        std::vector<final_stereo_edge_pair> kf_stereo_mates;
        std::vector<final_stereo_edge_pair> cf_stereo_mates;
        std::vector<KF_Temporal_Edge_Quads> quads;
    };

    std::deque<AdjacentQuadSnapshot> adjacent_quad_history_;

    //> One adjacent GPU temporal hop: src_mates owns the KF geometry that the quads point at
    struct GpuAdjacentQuadSnapshot
    {
        size_t src_frame_idx = 0;
        size_t dst_frame_idx = 0;
        std::vector<Merged_Refined_Stereo_Match_GPU> src_mates;
        std::vector<Temporal_Refined_Quad_Match> quads;
    };
    std::deque<GpuAdjacentQuadSnapshot> gpu_adjacent_quad_history_;

    //> Stereo GPU state of the frame before the current one, kept only while ENABLE_QUAD_PROPAGATION
    //> is on and the keyframe was retained, so the next frame can match the adjacent hop
    struct PreviousFrameGPUState
    {
        bool valid = false;
        size_t frame_idx = 0;
        int num_matches = 0;
        Merged_Refined_Stereo_Match_GPU* d_matches = nullptr;
        Precomputed_Edge_Patches_Photometry* d_left_patches = nullptr;
        Precomputed_Edge_Patches_Photometry* d_right_patches = nullptr;
        Precomputed_Edge_SIFT_Descriptor_GPU* d_left_sift = nullptr;
        Prepare_For_GPU_Pipeline::Ptr texture_owner;
        CUDA_Texture_Wrapper left_tex{nullptr, 0};
        CUDA_Texture_Wrapper right_tex{nullptr, 0};
    };
    PreviousFrameGPUState previous_frame_gpu_;

    void push_adjacent_veridical_snapshot();
    bool try_propagate_multihop_veridical_quads();
    const AdjacentQuadSnapshot *find_adjacent_snapshot(size_t kf_frame, size_t cf_frame) const;
    GpuAdjacentQuadSnapshot make_gpu_adjacent_quad_snapshot(size_t src_frame_idx, size_t dst_frame_idx, const std::vector<Temporal_Refined_Quad_Match> &quads) const;
    void push_gpu_adjacent_quad_snapshot(size_t src_frame_idx, size_t dst_frame_idx, const std::vector<Temporal_Refined_Quad_Match> &quads);
    const GpuAdjacentQuadSnapshot *find_gpu_adjacent_snapshot(size_t src_frame_idx, size_t dst_frame_idx) const;
    bool try_chain_gpu_quads(size_t src_frame_idx, size_t dst_frame_idx, const GpuAdjacentQuadSnapshot &last_hop, std::vector<Temporal_Refined_Quad_Match> &chained) const;
    //> After KF->CF pose estimation, keep only the inlier quads on that adjacent hop. Later chains use those inliers.
    void retain_inlier_quads_on_gpu_snapshot(size_t src_frame_idx, size_t dst_frame_idx, const std::vector<Temporal_Refined_Quad_Match> &pose_quads, const std::vector<size_t> &inlier_indices);
    void own_gpu_quad_kf_mates(std::vector<Temporal_Refined_Quad_Match> &quads);
    void stash_current_frame_gpu_for_propagation();
    void release_previous_frame_gpu_for_propagation();
    void print_GPU_temporal_quad_ambiguity_distribution() const;

    std::vector<Frame_Evaluation_Metrics> all_stereo_matches_metrics;
    std::vector<Frame_Evaluation_Metrics> all_temporal_matches_metrics;

    //> Pointers to the classes
    Dataset::Ptr dataset_ = nullptr;
    ThirdOrderEdgeDetectionCPU::Ptr TOED_left = nullptr;
    ThirdOrderEdgeDetectionCPU::Ptr TOED_right = nullptr;
    Stereo_Matches::Ptr stereo_matches_engine = nullptr;
    Temporal_Matches::Ptr temporal_matches_engine = nullptr;
    Utility::Ptr utility_tool = nullptr;
    MotionTracker::Ptr motion_tracker_engine = nullptr;

    Prepare_For_GPU_Pipeline::Ptr prepare_for_GPU_engine = nullptr;
    //> Keeps the keyframe CUDA texture owner alive while current-frame GPU prep is replaced.
    Prepare_For_GPU_Pipeline::Ptr keyframe_prepare_for_GPU_engine = nullptr;
    Stereo_Matches_GPU_Pipeline::Ptr stereo_matches_engine_GPU = nullptr;
    Temporal_Matches_GPU_Pipeline::Ptr temporal_matches_engine_GPU = nullptr;

    //> file stream for writing timing statistics
    std::ofstream timing_statistics_file;
    std::ofstream stereo_matches_timing_statistics_file;
    std::ofstream temporal_matches_timing_statistics_file;
};

#endif
