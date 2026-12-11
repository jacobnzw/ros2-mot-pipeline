#include "object_tracker/detector/yolo_detector_component.hpp"
#include "object_tracker/class_names.hpp"

#include <cv_bridge/cv_bridge.hpp>
#include <memory>
#include <object_tracker/metrics.hpp>
#include <opencv2/dnn/dnn.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/qos.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unsupported/Eigen/CXX11/Tensor>

namespace object_tracker {
namespace {

struct DetectionCandidate {
  int class_id;
  float score;
  cv::Rect2d box;
};

vision_msgs::msg::Detection2DArray decode_yolo_output(const InferenceResult &inference,
                                                      const std_msgs::msg::Header &header, double confidence_threshold,
                                                      double nms_threshold) {
  vision_msgs::msg::Detection2DArray detections_array;
  detections_array.header = header;
  auto &detections = detections_array.detections;

  if (inference.outputs.size() != 1) {
    throw std::runtime_error("YOLO decoder expects exactly one output tensor");
  }

  const auto &output = inference.outputs.front();
  const auto &output_info = output.GetTensorTypeAndShapeInfo();
  const auto &output_shape = output_info.GetShape();

  if (output_shape.size() != 3 || output_shape[0] != 1) {
    throw std::runtime_error("Expected YOLO output shape [1, 84, N] or [1, N, 84]");
  }

  constexpr int64_t feature_count = 4 + static_cast<int64_t>(kCocoClassNames.size());
  const bool channels_first = output_shape[1] == feature_count;
  const bool channels_last = output_shape[2] == feature_count;
  if (!channels_first && !channels_last) {
    throw std::runtime_error("Expected 84 YOLO features (4 box values and 80 COCO scores)");
  }
  const int64_t candidate_count = channels_first ? output_shape[2] : output_shape[1];
  const auto expected_value_count = static_cast<size_t>(output_shape[1] * output_shape[2]);
  if (candidate_count <= 0 || output_info.GetElementCount() != expected_value_count || inference.scale <= 0.0F ||
      inference.original_width <= 0 || inference.original_height <= 0) {
    throw std::runtime_error("YOLO output tensor or letterbox metadata is invalid");
  }

  // Eigen::TensorMap provides multi-dim indexing
  Eigen::TensorMap<Eigen::Tensor<const float, 3>> output_tensor(output.GetTensorData<float>(), output_shape[0],
                                                                output_shape[1], output_shape[2]);

  // TODO: use output_tensor indexing support instead of custom value_at accessor
  // const auto value_at = [&output, channels_first, candidate_count](int64_t feature, int64_t candidate) {
  //   const size_t index = channels_first ? static_cast<size_t>(feature * candidate_count + candidate)
  //                                       : static_cast<size_t>(candidate * 84 + feature);
  //   return output.values[index];
  // };

  // TODO: understand this!
  // We're pulling out data from inference.outputs std::vector<OutputTensor> using custom indexing accessor value_at
  std::vector<DetectionCandidate> candidates;
  for (int64_t candidate = 0; candidate < candidate_count; ++candidate) {

    // Choose the highest-scoring COCO class that maps to a KITTI tracking class.
    int class_id = -1;
    float score = -std::numeric_limits<float>::infinity();
    for (const auto &mapping : kCocoToKittiClasses) {
      const int class_index = mapping.coco_class_id;
      const float class_score = output_tensor(0, 4 + class_index, candidate);
      if (class_score > score) {
        score = class_score;
        class_id = class_index;
      }
    }
    if (class_id < 0 || !std::isfinite(score) || score < confidence_threshold) {
      continue;
    }

    // Convert BB coordinates from (x,y,w,h) -> (x0,y0,x1,y1)
    const double center_x = output_tensor(0, 0, candidate);
    const double center_y = output_tensor(0, 1, candidate);
    const double width = output_tensor(0, 2, candidate);
    const double height = output_tensor(0, 3, candidate);
    if (!std::isfinite(center_x) || !std::isfinite(center_y) || !std::isfinite(width) || !std::isfinite(height) ||
        width <= 0.0 || height <= 0.0) {
      continue;
    }
    // Top-left (x0, y0); bottom-right (x1, y1)
    const double x0 = std::clamp((center_x - width * 0.5 - inference.pad_left) / inference.scale, 0.0,
                                 static_cast<double>(inference.original_width));
    const double y0 = std::clamp((center_y - height * 0.5 - inference.pad_top) / inference.scale, 0.0,
                                 static_cast<double>(inference.original_height));
    const double x1 = std::clamp((center_x + width * 0.5 - inference.pad_left) / inference.scale, 0.0,
                                 static_cast<double>(inference.original_width));
    const double y1 = std::clamp((center_y + height * 0.5 - inference.pad_top) / inference.scale, 0.0,
                                 static_cast<double>(inference.original_height));
    if (x1 <= x0 || y1 <= y0) {
      continue;
    }
    // TODO: why not: width instead of: x1 - x0
    candidates.push_back({class_id, score, cv::Rect2d(x0, y0, x1 - x0, y1 - y0)});
  }

  for (const auto kitti_class_name : kKittiClassNames) {

    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<size_t> candidate_indices;
    for (size_t index = 0; index < candidates.size(); ++index) {
      if (kitti_class_for_coco(candidates[index].class_id) == kitti_class_name) {
        boxes.push_back(candidates[index].box);
        scores.push_back(candidates[index].score);
        candidate_indices.push_back(index);
      }
    }

    // Non-Maximum Suppression: filter out BBs that have the IoU (w/ highest confidence box) < nms_threshold
    std::vector<int> retained_indices;
    cv::dnn::NMSBoxes(boxes, scores, static_cast<float>(confidence_threshold), static_cast<float>(nms_threshold),
                      retained_indices);

    // Stuff detections into a std::vector
    for (const int retained_index : retained_indices) {
      const auto &candidate = candidates[candidate_indices.at(static_cast<size_t>(retained_index))];

      vision_msgs::msg::Detection2D detection;
      detection.header = header;
      detection.bbox.center.position.x = candidate.box.x + candidate.box.width * 0.5;
      detection.bbox.center.position.y = candidate.box.y + candidate.box.height * 0.5;
      detection.bbox.center.theta = 0.0;
      detection.bbox.size_x = candidate.box.width;
      detection.bbox.size_y = candidate.box.height;

      vision_msgs::msg::ObjectHypothesisWithPose result;
      result.hypothesis.class_id = std::to_string(candidate.class_id);
      result.hypothesis.score = candidate.score;

      detection.results.push_back(std::move(result)); // std::vector<ObjectHypothesisWithPose>
      detections.push_back(std::move(detection));
    }
  }

  // Sort detections by confidence
  std::sort(detections.begin(), detections.end(), [](const auto &left, const auto &right) {
    return left.results.front().hypothesis.score > right.results.front().hypothesis.score;
  });
  return detections_array;
}

} // namespace

YoloDetectorComponent::Latencies YoloDetectorComponent::measure_latencies(const rclcpp::Time &callback_start,
                                                                          const rclcpp::Time &image_stamp) {
  const auto image_stamp_ns = image_stamp.nanoseconds();
  double callback_interval_ms = 0.0;
  double image_stamp_interval_ms = 0.0;
  bool had_previous_image = false;
  int64_t frame_drop_count = 0;

  {
    std::lock_guard lock(metrics_mutex_);
    had_previous_image = has_previous_image_;
    if (had_previous_image) {
      callback_interval_ms =
          (callback_start - rclcpp::Time(previous_callback_start_ns_, callback_start.get_clock_type())).seconds() *
          1000.0;
      const int64_t stamp_interval_ns = image_stamp_ns - previous_image_stamp_ns_;
      image_stamp_interval_ms = static_cast<double>(stamp_interval_ns) / 1.0e6;
      if (stamp_interval_ns > 0) {
        const auto expected_frames =
            static_cast<int64_t>(std::llround(static_cast<double>(stamp_interval_ns) * expected_frame_rate_ / 1.0e9));
        frame_drop_count_ += std::max<int64_t>(0, expected_frames - 1);
      }
    }
    previous_callback_start_ns_ = callback_start.nanoseconds();
    previous_image_stamp_ns_ = image_stamp_ns;
    has_previous_image_ = true;
    frame_drop_count = frame_drop_count_;
  }

  return {
      callback_start,          image_stamp_ns,   callback_interval_ms,
      image_stamp_interval_ms, frame_drop_count, had_previous_image,
  };
}

YoloDetectorComponent::YoloDetectorComponent(const rclcpp::NodeOptions &options)
    : Node("yolo_detector_component", options) {

  // Input parameters modifiable during: ros2 component load
  // Example: -p model_path:=model/yolo/yolo11n.onnx -p image_topic:=/camera/image_raw
  declare_parameter("model_path", std::string(""));
  declare_parameter("image_topic", std::string("/image_raw"));
  // ~ == private topic to this node; resolves using this node's name
  declare_parameter("detection_topic", std::string("~/detections"));
  declare_parameter("confidence_threshold", 0.25);
  declare_parameter("nms_threshold", 0.45);
  declare_parameter("expected_frame_rate", 10.0);
  declare_parameter("q_depth", 1);
  declare_parameter("log_input_image", false);
  declare_parameter("log_detections", false);
  declare_parameter("recording_path", std::string("runs/recording.rrd"));

  confidence_threshold_ = get_parameter("confidence_threshold").as_double();
  nms_threshold_ = get_parameter("nms_threshold").as_double();
  expected_frame_rate_ = get_parameter("expected_frame_rate").as_double();
  const auto q_depth_param = get_parameter("q_depth").as_int();
  log_input_image_ = get_parameter("log_input_image").as_bool();
  log_detections_ = get_parameter("log_detections").as_bool();

  if (q_depth_param < 1) {
    throw std::invalid_argument("q_depth must be greater than zero");
  }
  const auto q_depth = static_cast<std::size_t>(q_depth_param);

  if (confidence_threshold_ < 0.0 || confidence_threshold_ > 1.0 || nms_threshold_ < 0.0 || nms_threshold_ > 1.0) {
    throw std::invalid_argument("confidence_threshold and nms_threshold must be in [0, 1]");
  }
  if (!std::isfinite(expected_frame_rate_) || expected_frame_rate_ <= 0.0) {
    throw std::invalid_argument("expected_frame_rate must be finite and greater than zero");
  }

  steady_clock_ = std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME);
  metrics::initialize_rerun(get_parameter("recording_path").as_string());

  const auto model_path = get_parameter("model_path").as_string();
  if (model_path.empty()) {
    RCLCPP_ERROR(get_logger(), "Parameter 'model_path' is required before loading the detector component.");
    return;
  }

  // Allocate an OnnxModel on the heap, constructs it with the path, and wrap w/ shared_ptr.
  try {
    model_ = std::make_shared<OnnxModel>(model_path);
  } catch (const std::exception &ex) {
    RCLCPP_ERROR(get_logger(), "Failed to initialize the ONNX model from '%s': %s", model_path.c_str(), ex.what());
    throw;
  }

  // Create subscription for the image_topic and bind callback
  // TODO: Tune QoS
  const auto image_topic = get_parameter("image_topic").as_string();
  const auto qos_sub = rclcpp::SensorDataQoS().keep_last(q_depth);
  image_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
      image_topic, qos_sub,
      [this](const sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) { this->imageCallback(msg); });

  // Create publisher for the detection_topic
  // TODO: Tune QoS
  const auto detection_topic = get_parameter("detection_topic").as_string();
  const auto qos_pub = rclcpp::SensorDataQoS().keep_last(1);
  detections_pub_ = create_publisher<msg::TimedDetection2DArray>(detection_topic, qos_pub);

  RCLCPP_INFO(get_logger(), "YOLO detector component initialized with model '%s'.", model_path.c_str());
}

void YoloDetectorComponent::imageCallback(const sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
  const auto callback_start = steady_clock_->now();
  if (!model_) {
    RCLCPP_FATAL_THROTTLE(get_logger(), *get_clock(), 5000, "Detector model is not loaded.");
    return;
  }
  const auto latencies = measure_latencies(callback_start, rclcpp::Time(msg->header.stamp));

  if (latencies.had_previous_image) {
    metrics::log_scalar("detector/callback_interval_ms", latencies.callback_interval_ms, latencies.image_stamp_ns);
  }
  metrics::log_scalar("detector/frame_drop_count", static_cast<double>(latencies.frame_drop_count),
                      latencies.image_stamp_ns);

  try {
    // Model inference: run the incomming image through the YOLO detector
    const auto cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    const auto inference = model_->infer(cv_ptr->image);

    // Decode YOLO detections
    auto detections = decode_yolo_output(inference, msg->header, confidence_threshold_, nms_threshold_);
    RCLCPP_DEBUG(get_logger(), "Decoded %zu detections", detections.detections.size());

    auto timed_detections = std::make_unique<msg::TimedDetection2DArray>();
    timed_detections->detections = std::move(detections);
    timed_detections->detector_start_steady_ns = latencies.callback_start.nanoseconds();

    const auto image_age_ms =
        (get_clock()->now() - rclcpp::Time(msg->header.stamp, get_clock()->get_clock_type())).seconds() * 1000.0;

    // Log latencies & (conditionally) images w/ detections
    metrics::log_scalar("detector/preprocessing_latency_ms", inference.preprocessing_latency_ms,
                        latencies.image_stamp_ns);
    metrics::log_scalar("detector/inference_latency_ms", inference.inference_latency_ms, latencies.image_stamp_ns);
    if (log_input_image_) {
      metrics::log_encoded_image("camera/image_raw/compressed", msg, latencies.image_stamp_ns);
    }
    if (log_detections_) {
      metrics::log_detections("detector/detections", timed_detections->detections, kCocoClassNames,
                              latencies.image_stamp_ns);
    }

    RCLCPP_DEBUG(get_logger(), "Publishing timed detections at %p", static_cast<void *>(timed_detections.get()));
    detections_pub_->publish(std::move(timed_detections));
    const auto callback_duration_ms = (steady_clock_->now() - latencies.callback_start).seconds() * 1000.0;
    metrics::log_scalar("detector/callback_duration_ms", callback_duration_ms, latencies.image_stamp_ns);

    if (latencies.had_previous_image) {
      RCLCPP_DEBUG_THROTTLE(get_logger(), *get_clock(), 500,
                            "callback_interval=%.1f ms image_stamp_interval=%.1f ms "
                            "preprocessing=%.1f ms inference=%.1f ms callback_duration=%.1f ms image_age=%.1f ms",
                            latencies.callback_interval_ms, latencies.image_stamp_interval_ms,
                            inference.preprocessing_latency_ms, inference.inference_latency_ms, callback_duration_ms,
                            image_age_ms);
    }

  } catch (const std::exception &ex) {
    RCLCPP_ERROR(get_logger(), "Inference failed: %s", ex.what());
  }
}

} // namespace object_tracker

RCLCPP_COMPONENTS_REGISTER_NODE(object_tracker::YoloDetectorComponent)
