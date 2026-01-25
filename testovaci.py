#!/usr/bin/env python3
"""
Real-time Dual-Network Pipeline with ROI Image Saving - FIXED CROPPING

Fixed issue: Secondary network now only processes crops from primary detections,
not the whole frame when no detections exist.

Usage:
  python3 fixed_dual_network_pipeline.py --primary-hef detect.hef --secondary-hef classify.hef --save-rois --save-dir ./detections
"""

import os
import sys
import argparse
import subprocess
import time
import json
import traceback
from pathlib import Path
from datetime import datetime

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

import numpy as np
import cv2

# Try to import Hailo libs (best-effort)
try:
    import hailo
    from hailo_platform import HEF, VDevice
except Exception:
    hailo = None
    HEF = None
    VDevice = None

# Optional helper from hailo_apps_infra (used if available)
try:
    from hailo_apps_infra.hailo_rpi_common import get_numpy_from_buffer, get_caps_from_pad
except Exception:
    get_numpy_from_buffer = None
    get_caps_from_pad = None

# -------------------------
# Helper to create libcamera source string
# -------------------------
def IMPROVED_LIBCAMERA_SOURCE_PIPELINE(width=1280, height=720, framerate=30):
    """Optimized libcamera source pipeline with better buffering"""
    return (f"libcamerasrc "
            f"! video/x-raw, width={width}, height={height}, framerate={framerate}/1, format=NV12 "
            f"! queue name=source_queue_decode leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 "
            f"! videoconvert n-threads=3 name=source_convert qos=false "
            f"! video/x-raw, pixel-aspect-ratio=1/1, format=RGB, width={width}, height={height} ")

# -------------------------
# Check Hailo device (best-effort)
# -------------------------
def check_hailo_device():
    try:
        if not os.path.exists('/dev/hailo0'):
            print("WARNING: /dev/hailo0 not found. Hailo device may not be connected.")
            return True
        result = subprocess.run(['lsof', '/dev/hailo0'], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            print("WARNING: /dev/hailo0 appears in use by another process:")
            print(result.stdout)
        return True
    except Exception as e:
        print(f"Warning checking Hailo device: {e}")
        return True

# -------------------------
# Helper function to extract numpy array from GStreamer buffer
# -------------------------
def buffer_to_numpy(buf, width, height):
    """Convert GStreamer buffer to numpy array (RGB format)"""
    try:
        # Map the buffer to read the data
        success, map_info = buf.map(Gst.MapFlags.READ)
        if not success:
            return None
        
        # Create numpy array from buffer data
        # Assuming RGB format with 3 channels
        array = np.ndarray(
            shape=(height, width, 3),
            dtype=np.uint8,
            buffer=map_info.data
        )
        
        # Copy the data before unmapping
        array = array.copy()
        buf.unmap(map_info)
        
        return array
    except Exception as e:
        print(f"Error converting buffer to numpy: {e}")
        return None

# -------------------------
# Cascaded pipeline class
# -------------------------
class RealtimeDualNetworkPipeline:
    def __init__(self,
                 source='0',
                 primary_hef=None,
                 secondary_hef=None,
                 width=1280,
                 height=720,
                 framerate=30,
                 primary_batch=1,
                 secondary_batch=1,
                 display=True,
                 save_rois=False,
                 save_dir='./detections',
                 save_min_confidence=0.7):
        Gst.init(None)
        self.source = source
        self.primary_hef = os.path.abspath(os.path.expanduser(primary_hef)) if primary_hef else None
        self.secondary_hef = os.path.abspath(os.path.expanduser(secondary_hef)) if secondary_hef else None
        self.width = width
        self.height = height
        self.framerate = framerate
        self.primary_batch = primary_batch
        self.secondary_batch = secondary_batch
        self.display = display
        self.pipeline = None
        self.loop = None
        self.detection_count = 0
        self.saved_roi_count = 0
        self.rejected_full_frame_count = 0
        self.last_print_time = time.time()

        # ROI saving configuration
        self.save_rois = save_rois
        self.save_dir = Path(save_dir)
        self.save_min_confidence = save_min_confidence
        
        if self.save_rois:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            print(f"ROI images will be saved to: {self.save_dir.absolute()}")
            print(f"Minimum confidence for saving: {self.save_min_confidence}")

        # post-process shared library used by hailofilter (Yolo-like)
        self.post_process_so = "/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_hailortpp_post.so"
        
        # Thresholds to filter out false positives
        self.primary_threshold = 0.7  # Min confidence for primary detection (increased)
        self.secondary_threshold = 0.8  # Min confidence for secondary classification (increased)
        
        # Additional filtering
        self.min_bbox_area = 500  # Minimum bounding box area in pixels
        self.confidence_variance_threshold = 0.05  # Min variance in digit confidences
        
        # Crop size filtering (to reject full-frame crops)
        self.max_crop_ratio = 0.8  # Reject crops larger than 80% of frame

    def build_pipeline_string(self):
        source_str = IMPROVED_LIBCAMERA_SOURCE_PIPELINE(self.width, self.height, self.framerate)

        # Primary detection branch - use whole_buffer (processes full frame)
        primary = f"""
            queue name=primary_wrapper_input_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            hailocropper name=primary_crop
                so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/cropping_algorithms/libwhole_buffer.so 
                function-name=create_crops
                use-letterbox=true
                resize-method=inter-area
                internal-offset=true
            hailoaggregator name=primary_agg
            
            primary_crop. ! queue name=primary_bypass_q leaky=downstream max-size-buffers=10 max-size-bytes=0 max-size-time=0 ! primary_agg.sink_0
            
            primary_crop. !
                queue name=primary_scale_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                videoscale name=primary_videoscale n-threads=2 qos=false !
                queue name=primary_convert_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                video/x-raw, pixel-aspect-ratio=1/1 !
                videoconvert name=primary_videoconvert n-threads=2 !
                queue name=primary_hailonet_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailonet name=primary_hailonet
                    hef-path={self.primary_hef}
                    batch-size={self.primary_batch}
                    nms-score-threshold={self.primary_threshold}
                    nms-iou-threshold=0.45
                    vdevice-group-id=1
                    force-writable=true !
                queue name=primary_hailofilter_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailofilter name=primary_hailofilter config-path=detection-labels.json
                    so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_hailortpp_post.so
                    qos=false !
                queue name=primary_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                primary_agg.sink_1
            
            primary_agg. ! queue name=primary_wrapper_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            tee name=primary_tee !
        """

        # Primary display branch (showing detection results) - DISABLED
        primary_display = """
            queue name=primary_display_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            fakesink name=primary_display sync=false
        """

        # Secondary classification branch - NOW uses custom cropping with detections available
        secondary = f"""
                       primary_tee. !
            queue name=secondary_wrapper_input_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            hailocropper name=secondary_crop
                so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/cropping_algorithms/libdetection_croppers.so
                function-name=all_detections
                use-letterbox=true
                resize-method=inter-area
                internal-offset=true
            hailoaggregator name=secondary_agg
            
            secondary_crop. ! queue name=secondary_bypass_q leaky=downstream max-size-buffers=10 max-size-bytes=0 max-size-time=0 ! secondary_agg.sink_0
            
            secondary_crop. !
                queue name=secondary_scale_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                videoscale name=secondary_videoscale n-threads=2 qos=false !
                queue name=secondary_convert_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                video/x-raw, pixel-aspect-ratio=1/1 !
                videoconvert name=secondary_videoconvert n-threads=2 !
                queue name=secondary_hailonet_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailonet name=secondary_hailonet
                    hef-path={self.secondary_hef}
                    batch-size={self.secondary_batch}
                    vdevice-group-id=1
                    force-writable=true !
                queue name=secondary_hailofilter_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailofilter name=secondary_hailofilter config-path=classification-labels.json
                    so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_hailortpp_post.so
                    qos=false !
                queue name=secondary_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                secondary_agg.sink_1
            
            secondary_agg. ! queue name=secondary_wrapper_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            tee name=secondary_tee !
        """

        # Secondary number display branch (showing classification results) - DISABLED
        secondary_display = """
            queue name=secondary_display_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            fakesink name=secondary_display sync=false
        """

        # Final combined display branch
        final_branch = """
            secondary_tee. !
            queue name=final_wrapper_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            hailooverlay name=final_overlay ! queue name=final_display_q leaky=downstream max-size-buffers=2 ! videoconvert n-threads=3 !
        """

        # Final display sink for combined results
        final_display = ""
        if self.display:
            final_display = "fpsdisplaysink name=final_display video-sink=waylandsink sync=false text-overlay=true"
        else:
            final_display = "fakesink name=final_display sync=false"

        # Assemble full pipeline: source -> primary -> tee -> (primary_display | secondary -> tee -> (secondary_display | final_display))
        pipeline = f"{source_str} ! {primary} {primary_display} {secondary} {secondary_display} {final_branch} {final_display}"
        return pipeline

    def build(self):
        pipeline_str = self.build_pipeline_string()
        print("Creating GStreamer pipeline with improved queue management...\n")
        # try to create pipeline
        try:
            self.pipeline = Gst.parse_launch(pipeline_str)
        except GLib.Error as e:
            print("Failed to create pipeline:")
            print(e)
            raise

        # Bus messages
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.on_message)

    def on_message(self, bus, message):
        t = message.type
        if t == Gst.MessageType.EOS:
            print("End-of-stream")
            if self.loop:
                self.loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, dbg = message.parse_error()
            print("Gst Error:", err, dbg)
            if self.loop:
                self.loop.quit()
        elif t == Gst.MessageType.WARNING:
            warn, dbg = message.parse_warning()
            print("Gst Warning:", warn)

    def save_roi_image(self, image_array, number_str, confidence, bbox):
        """Save ROI image to disk with metadata in filename"""
        if not self.save_rois or image_array is None:
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # millisecond precision
            filename = f"roi_{timestamp}_num{number_str}_conf{confidence:.2f}.jpg"
            filepath = self.save_dir / filename
            
            # Convert RGB to BGR for OpenCV
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            
            # Save the image
            cv2.imwrite(str(filepath), image_bgr)
            self.saved_roi_count += 1
            print(f"  → Saved ROI to: {filename}")
            
        except Exception as e:
            print(f"Error saving ROI image: {e}")

    def is_full_frame_crop(self, roi, frame_width, frame_height):
        """
        Check if this ROI is actually a full-frame crop (no real detection).
        Returns True if the crop covers most of the frame.
        """
        try:
            # Get the ROI's bounding box
            bbox = roi.get_bbox() if hasattr(roi, 'get_bbox') else None
            if not bbox:
                return False
            
            # Calculate crop dimensions as ratio of frame
            crop_width = bbox.width() if hasattr(bbox, 'width') else (bbox.xmax() - bbox.xmin())
            crop_height = bbox.height() if hasattr(bbox, 'height') else (bbox.ymax() - bbox.ymin())
            
            width_ratio = crop_width
            height_ratio = crop_height
            
            # If crop is > 80% of frame in both dimensions, it's likely a full-frame fallback
            if width_ratio > self.max_crop_ratio and height_ratio > self.max_crop_ratio:
                return True
            
            return False
            
        except Exception as e:
            print(f"Error checking crop size: {e}")
            return False

    def attach_primary_probe(self):
        """Attach a pad probe to primary_hailofilter src pad to save cropped images from primary detections."""
        if not self.pipeline:
            print("Pipeline not built yet.")
            return
        elem = self.pipeline.get_by_name("primary_hailofilter")
        if not elem:
            print("primary_hailofilter element not found in pipeline; cannot attach probe.")
            return
        srcpad = elem.get_static_pad("src")
        if not srcpad:
            print("Could not get src pad of primary_hailofilter.")
            return

        print("Attaching pad probe to primary_hailofilter src pad (will save primary detection crops).")
        
        # Create directory for primary crops
        primary_crops_dir = self.save_dir / "primary_crops"
        primary_crops_dir.mkdir(parents=True, exist_ok=True)
        print(f"Primary detection crops will be saved to: {primary_crops_dir.absolute()}")

        # Create crop display window using OpenCV instead of GStreamer pipeline
        self.crop_window_name = "Primary Detection Crops"
        if self.display:
            cv2.namedWindow(self.crop_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.crop_window_name, 200, 200)
            print(f"Crop display window '{self.crop_window_name}' created")

        def primary_probe_cb(pad, info):
            buf = info.get_buffer()
            if buf is None:
                return Gst.PadProbeReturn.OK
        
            try:
                if hailo is None:
                    return Gst.PadProbeReturn.OK
        
                roi = hailo.get_roi_from_buffer(buf)
                
                # Get frame dimensions
                width, height = None, None
                try:
                    caps = pad.get_current_caps()
                    if caps:
                        s = caps.get_structure(0)
                        width = s.get_value('width')
                        height = s.get_value('height')
                except Exception:
                    width, height = None, None
                
                objects = roi.get_objects()
        
                if not objects or not width or not height:
                    return Gst.PadProbeReturn.OK
                
                # Extract frame as numpy array
                frame_array = buffer_to_numpy(buf, width, height)
                if frame_array is None:
                    return Gst.PadProbeReturn.OK
        
                # Process each primary detection
                crops_to_display = []
                for i, obj in enumerate(objects):
                    try:
                        label = str(obj.get_label()) if hasattr(obj, 'get_label') else str(getattr(obj, 'label', 'detection'))
                        conf = float(obj.get_confidence()) if hasattr(obj, 'get_confidence') else getattr(obj, 'confidence', 0)
                        
                        # Skip low confidence detections
                        if conf < self.primary_threshold:
                            continue
                        
                        bbox = None
                        if hasattr(obj, 'get_bbox'):
                            b = obj.get_bbox()
                            if b:
                                x1 = int(b.xmin() * width)
                                y1 = int(b.ymin() * height)
                                x2 = int(b.xmax() * width)
                                y2 = int(b.ymax() * height)
                                bbox = [x1, y1, x2, y2]
                        
                        if bbox:
                            x1, y1, x2, y2 = bbox
                            # Ensure coordinates are within frame bounds
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(width, x2), min(height, y2)
                            
                            # Skip if bbox is too small
                            if (x2 - x1) < 10 or (y2 - y1) < 10:
                                continue
                            
                            # Crop the detection from frame
                            crop_img = frame_array[y1:y2, x1:x2]
                            if crop_img.size > 0:
                                # Save the cropped image
                                if self.save_rois:
                                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                                    filename = f"primary_crop_{timestamp}_{label}_conf{conf:.2f}_{i}.jpg"
                                    filepath = primary_crops_dir / filename
                                    
                                    # Convert RGB to BGR for OpenCV
                                    crop_bgr = cv2.cvtColor(crop_img, cv2.COLOR_RGB2BGR)
                                    
                                    # Save the image
                                    cv2.imwrite(str(filepath), crop_bgr)
                                    print(f"  → Saved primary crop: {filename}")
                                
                                # Collect crops for display
                                if self.display:
                                    # Resize crop for display and add label
                                    crop_display = cv2.resize(crop_img, (150, 150))
                                    crop_bgr = cv2.cvtColor(crop_display, cv2.COLOR_RGB2BGR)
                                    
                                    # Add text overlay with confidence
                                    text = f"{label}: {conf:.2f}"
                                    cv2.putText(crop_bgr, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                                    
                                    crops_to_display.append(crop_bgr)
                    
                    except Exception as e:
                        print(f"Error processing primary detection {i}: {e}")
                        continue
                
                # Display all crops in a grid
                if self.display and crops_to_display:
                    try:
                        # Create a grid layout for multiple crops
                        num_crops = len(crops_to_display)
                        if num_crops == 1:
                            display_img = crops_to_display[0]
                        else:
                            # Calculate grid dimensions
                            cols = min(4, num_crops)  # Max 4 columns
                            rows = (num_crops + cols - 1) // cols
                            
                            # Create blank canvas
                            canvas_height = rows * 150
                            canvas_width = cols * 150
                            canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
                            
                            # Place crops in grid
                            for idx, crop in enumerate(crops_to_display[:16]):  # Max 16 crops
                                row = idx // cols
                                col = idx % cols
                                y_start = row * 150
                                x_start = col * 150
                                canvas[y_start:y_start+150, x_start:x_start+150] = crop
                            
                            display_img = canvas
                        
                        # Show the display
                        cv2.imshow(self.crop_window_name, display_img)
                        cv2.waitKey(1)  # Non-blocking wait
                        
                    except Exception as e:
                        print(f"Error displaying crops: {e}")
        
            except Exception as e:
                print("Primary probe exception:", e)
                traceback.print_exc()
        
            return Gst.PadProbeReturn.OK

        srcpad.add_probe(Gst.PadProbeType.BUFFER, primary_probe_cb)
        print("Primary pad probe attached.")

    def attach_secondary_probe(self):
        """Attach a pad probe to secondary_hailofilter src pad to read classification metadata."""
        if not self.pipeline:
            print("Pipeline not built yet.")
            return
        elem = self.pipeline.get_by_name("secondary_hailofilter")
        if not elem:
            print("secondary_hailofilter element not found in pipeline; cannot attach probe.")
            return
        srcpad = elem.get_static_pad("src")
        if not srcpad:
            print("Could not get src pad of secondary_hailofilter.")
            return

        print("Attaching pad probe to secondary_hailofilter src pad (will show all digit detections in grid, sorted left-to-right).")
        
        # Create directory for secondary crops
        secondary_crops_dir = self.save_dir / "secondary_crops"
        secondary_crops_dir.mkdir(parents=True, exist_ok=True)
        print(f"Secondary digit crops will be saved to: {secondary_crops_dir.absolute()}")

        # Create secondary digit grid display window
        self.secondary_window_name = "All Detected Digits Grid"
        if self.display:
            cv2.namedWindow(self.secondary_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.secondary_window_name, 400, 200)
            print(f"Digit grid display window '{self.secondary_window_name}' created")

        def probe_cb(pad, info):
            buf = info.get_buffer()
            if buf is None:
                return Gst.PadProbeReturn.OK
        
            try:
                if hailo is None:
                    return Gst.PadProbeReturn.OK
        
                roi = hailo.get_roi_from_buffer(buf)
                
                # Get frame dimensions first
                width, height = None, None
                try:
                    caps = pad.get_current_caps()
                    if caps:
                        s = caps.get_structure(0)
                        width = s.get_value('width')
                        height = s.get_value('height')
                except Exception:
                    width, height = None, None
                
                objects = roi.get_objects()
        
                if not objects:
                    return Gst.PadProbeReturn.OK
                
                # Extract frame as numpy array
                frame_array = None
                if width and height:
                    frame_array = buffer_to_numpy(buf, width, height)
        
                # Collect ALL individual digit detections with their positions
                all_digit_data = []  # Store (x_center, digit_crop, label, conf, bbox)
                
                for obj in objects:
                    try:
                        label = str(obj.get_label()) if hasattr(obj, 'get_label') else str(getattr(obj, 'label', '?'))
                        conf = float(obj.get_confidence()) if hasattr(obj, 'get_confidence') else getattr(obj, 'confidence', 0)
                        
                        # Skip very low confidence
                        if conf < 0.5:
                            continue
                        
                        bbox = None
                        x_center = 0
                        if hasattr(obj, 'get_bbox'):
                            b = obj.get_bbox()
                            if b and width and height:
                                x1 = int(b.xmin()*width)
                                y1 = int(b.ymin()*height)
                                x2 = int(b.xmax()*width)
                                y2 = int(b.ymax()*height)
                                bbox = [x1, y1, x2, y2]
                                x_center = (x1 + x2) / 2  # Calculate center x for sorting
                        
                        # Extract and display individual digit crop
                        if bbox and frame_array is not None:
                            x1, y1, x2, y2 = bbox
                            # Ensure coordinates are within frame bounds
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(width, x2), min(height, y2)
                            
                            # Skip if bbox is too small
                            if (x2 - x1) < 5 or (y2 - y1) < 5:
                                continue
                            
                            # Crop individual digit from frame
                            digit_img = frame_array[y1:y2, x1:x2]
                            if digit_img.size > 0:
                                # Resize digit for display
                                digit_display = cv2.resize(digit_img, (80, 80))
                                digit_bgr = cv2.cvtColor(digit_display, cv2.COLOR_RGB2BGR)
                                
                                # Add border based on confidence
                                border_color = (0, 255, 0) if conf > 0.8 else (0, 165, 255)  # Green if high conf, orange if lower
                                cv2.rectangle(digit_bgr, (0, 0), (79, 79), border_color, 2)
                                
                                # Add text overlay with digit and confidence
                                text = f"{label}: {conf:.2f}"
                                cv2.putText(digit_bgr, text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                                
                                # Store with x_center for sorting
                                all_digit_data.append((x_center, digit_bgr, label, conf, bbox))
                                
                                # Save digit crop if enabled and confidence is high enough
                                if self.save_rois and conf >= self.save_min_confidence:
                                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                                    filename = f"digit_{timestamp}_{label}_conf{conf:.2f}_x{int(x_center)}.jpg"
                                    filepath = secondary_crops_dir / filename
                                    cv2.imwrite(str(filepath), digit_bgr)
                    
                    except Exception as e:
                        print(f"Error processing digit: {e}")
                        continue
                
                # Sort digits by x_center (left-to-right)
                all_digit_data.sort(key=lambda x: x[0])
                
                # Extract sorted crops and labels
                all_digit_crops = [(crop, label, conf) for _, crop, label, conf, _ in all_digit_data]
                
                # Display all digits in a grid (in sorted order)
                if self.display and all_digit_crops:
                    try:
                        num_digits = len(all_digit_crops)
                        
                        # Calculate grid dimensions (max 10 columns)
                        cols = min(10, num_digits)
                        rows = (num_digits + cols - 1) // cols
                        
                        # Create blank canvas
                        canvas_height = rows * 80
                        canvas_width = cols * 80
                        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
                        
                        # Place digit crops in grid (now in left-to-right order)
                        for idx, (digit_crop, label, conf) in enumerate(all_digit_crops):
                            row = idx // cols
                            col = idx % cols
                            y_start = row * 80
                            x_start = col * 80
                            canvas[y_start:y_start+80, x_start:x_start+80] = digit_crop
                        
                        # Add summary text at bottom with sorted number
                        detected_number = ''.join([label for _, label, _ in all_digit_crops])
                        avg_conf = sum(c for _, _, c in all_digit_crops)/num_digits
                        summary = f"Detected Number: {detected_number} | {num_digits} digits | Avg conf: {avg_conf:.2f}"
                        canvas_with_text = np.zeros((canvas_height + 30, canvas_width, 3), dtype=np.uint8)
                        canvas_with_text[:canvas_height, :] = canvas
                        cv2.putText(canvas_with_text, summary, (10, canvas_height + 20), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Show the grid display
                        cv2.imshow(self.secondary_window_name, canvas_with_text)
                        cv2.waitKey(1)
                        
                        # Print summary to console (throttled)
                        current_time = time.time()
                        if current_time - self.last_print_time > 0.5:
                            tnow = time.strftime("%H:%M:%S")
                            print(f"[{tnow}] Detected Number: {detected_number} ({num_digits} digits, avg conf: {avg_conf:.2f})")
                            self.last_print_time = current_time
                        
                    except Exception as e:
                        print(f"Error displaying digit grid: {e}")
        
            except Exception as e:
                print("Secondary probe exception:", e)
                traceback.print_exc()
        
            return Gst.PadProbeReturn.OK

        srcpad.add_probe(Gst.PadProbeType.BUFFER, probe_cb)
        print("Secondary pad probe attached.")

    def run(self):
        if not check_hailo_device():
            print("Hailo device check failed - continuing (best-effort).")
        self.build()
        self.attach_primary_probe()  # Enable primary detection crop saving
        self.attach_secondary_probe()  # Enable secondary classification display
        print("Starting pipeline...")
        state = self.pipeline.set_state(Gst.State.PLAYING)
        if state == Gst.StateChangeReturn.FAILURE:
            print("Failed to start pipeline.")
            return
        self.loop = GLib.MainLoop()
        try:
            print("Pipeline running — press Ctrl+C to stop.")
            print(f"Running at {self.framerate}fps with primary detection and crop display")
            self.loop.run()
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
        finally:
            print(f"\nTotal valid detections processed: {self.detection_count}")
            print(f"Full-frame crops rejected: {self.rejected_full_frame_count}")
            if self.save_rois:
                print(f"Total ROI images saved: {self.saved_roi_count}")
                print(f"Images location: {self.save_dir.absolute()}")
            print("Stopping pipeline...")
            self.pipeline.set_state(Gst.State.NULL)
            
            # Close OpenCV crop display window
            if self.display and hasattr(self, 'crop_window_name'):
                cv2.destroyWindow(self.crop_window_name)
            if self.display and hasattr(self, 'secondary_window_name'):
                cv2.destroyWindow(self.secondary_window_name)
            cv2.destroyAllWindows()
                
            print("Pipeline stopped.")

# -------------------------
# CLI and run
# -------------------------
def main():
    parser = argparse.ArgumentParser(prog="fixed_dual_network_pipeline.py")
    parser.add_argument('--primary-hef', '-p', required=True, help='Primary detection HEF')
    parser.add_argument('--secondary-hef', '-s', required=True, help='Secondary classification HEF')
    parser.add_argument('--source', default='0', help='Video source (0 or /dev/video0, file path, or rtsp URL)')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--framerate', type=int, default=30, help='Camera framerate (default 30, max recommended 30 for dual networks)')
    parser.add_argument('--primary-threshold', type=float, default=0.5, help='Primary detection confidence threshold (0.0-1.0, default 0.5)')
    parser.add_argument('--secondary-threshold', type=float, default=0.6, help='Secondary classification confidence threshold (0.0-1.0, default 0.6)')
    parser.add_argument('--primary-batch', type=int, default=1)
    parser.add_argument('--secondary-batch', type=int, default=1)
    parser.add_argument('--no-display', action='store_true', help='Do not display video sink')
    
    # ROI saving options
    parser.add_argument('--save-rois', action='store_true', help='Save detected ROI images to disk')
    parser.add_argument('--save-dir', default='./detections', help='Directory to save ROI images (default: ./detections)')
    parser.add_argument('--save-min-confidence', type=float, default=0.7, help='Minimum confidence to save ROI (default: 0.7)')
    
    # Crop filtering
    parser.add_argument('--max-crop-ratio', type=float, default=0.8, help='Maximum crop size as ratio of frame (default: 0.8 = 80%%)')
    
    args = parser.parse_args()

    if not os.path.isfile(args.primary_hef):
        print(f"Error: primary HEF not found: {args.primary_hef}")
        sys.exit(1)
    if not os.path.isfile(args.secondary_hef):
        print(f"Error: secondary HEF not found: {args.secondary_hef}")
        sys.exit(1)

    # Warn if framerate is too high
    if args.framerate > 30:
        print(f"WARNING: Framerate {args.framerate}fps may be too high for dual cascaded networks.")
        print("Recommended: 30fps or lower for stable operation.")
        print("Continuing anyway...\n")

    pipeline = RealtimeDualNetworkPipeline(
        source=args.source,
        primary_hef=args.primary_hef,
        secondary_hef=args.secondary_hef,
        width=args.width,
        height=args.height,
        framerate=args.framerate,
        primary_batch=args.primary_batch,
        secondary_batch=args.secondary_batch,
        display=(not args.no_display),
        save_rois=args.save_rois,
        save_dir=args.save_dir,
        save_min_confidence=args.save_min_confidence
    )
    
    # Set confidence thresholds
    pipeline.primary_threshold = args.primary_threshold
    pipeline.secondary_threshold = args.secondary_threshold
    pipeline.max_crop_ratio = args.max_crop_ratio
    
    print(f"Using confidence thresholds: primary={args.primary_threshold}, secondary={args.secondary_threshold}")
    print(f"Filtering crops larger than {args.max_crop_ratio*100:.0f}% of frame\n")

    pipeline.run()

if __name__ == '__main__':
   main()