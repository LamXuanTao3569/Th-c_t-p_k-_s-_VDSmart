import os
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from torchvision import transforms
import argparse
from datetime import datetime
import pandas as pd
import time
from ultralytics import YOLO
import signal
import sys
import onnx
from onnx import helper
import psutil

full_classes = ['neutral', 'happy', 'sad', 'surprise', 'fear', 'disgust', 'angry']
shutdown_flag = False

def signal_handler(sig, frame):
    global shutdown_flag
    print("Received Ctrl+C, shutting down...")
    shutdown_flag = True
    cv2.destroyAllWindows()
    sys.exit(0)

def convert_onnx_to_int32(onnx_path, output_path):
    try:
        print(f"Converting {onnx_path} to INT32...")
        model = onnx.load(onnx_path)
        for init in model.graph.initializer:
            if init.data_type == onnx.TensorProto.INT64:
                init.data_type = onnx.TensorProto.INT32
                init.raw_data = np.frombuffer(init.raw_data, dtype=np.int64).astype(np.int32).tobytes()
        for node in model.graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.INTS and attr.ints:
                    attr.ints[:] = [int(x) for x in attr.ints]
                elif attr.type == onnx.AttributeProto.INT and attr.i:
                    attr.i = int(attr.i)
        onnx.checker.check_model(model)
        onnx.save(model, output_path)
        print(f"Saved converted model to {output_path}")
        return True
    except Exception as e:
        print(f"[Error] Failed to convert ONNX model to INT32: {e}")
        return False

def create_excel_log(excel_path):
    try:
        df = pd.DataFrame(columns=['Frame_ID', 'Timestamp', 'Bounding_Box_X1', 'Bounding_Box_Y1', 
                                   'Bounding_Box_X2', 'Bounding_Box_Y2', 'Emotion_Label', 'Confidence', 
                                   'Yaw', 'Pitch', 'Roll', 'Debug_Image'])
        df.to_excel(excel_path, index=False)
        print(f"Created Excel log with header: {excel_path}")
    except Exception as e:
        print(f"[Error] Failed to create Excel log {excel_path}: {e}")

def update_excel_log(excel_path, new_data):
    try:
        if os.path.exists(excel_path):
            existing_df = pd.read_excel(excel_path)
            new_df = pd.DataFrame(new_data)
            updated_df = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            updated_df = pd.DataFrame(new_data)
        updated_df.to_excel(excel_path, index=False)
        print(f"Updated Excel log: {excel_path}")
        del new_data[:]
    except Exception as e:
        print(f"[Error] Failed to update Excel log: {e}")

def calculate_head_pose(box, frame_width, frame_height):
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    # Yaw: Dựa trên độ lệch ngang của trung tâm box
    yaw = ((center_x - frame_width / 2) / (frame_width / 2)) * 45  # Chuẩn hóa thành góc

    # Pitch: Dựa trên tỷ lệ chiều cao/rộng của box
    aspect_ratio = box_height / max(box_width, 1)
    pitch = (aspect_ratio - 1.0) * 60  # Chuẩn hóa dựa trên tỷ lệ điển hình

    # Roll: Ước lượng đơn giản từ độ lệch dọc (giả định cân đối)
    roll = 0  # YOLOv8n-face không cung cấp keypoint, giả định roll nhỏ
    
    return yaw, pitch, roll

def parse_args():
    parser = argparse.ArgumentParser(description="Real-time face detection with YOLOv8n-face, head pose estimation, and FPS display")
    parser.add_argument('--rtsp_url', type=str, default='rtsp://admin:vDspaSSw0rd@10.0.0.64:554')
    parser.add_argument('--onnx_path', type=str, default='./ddamfn_affectnet7.onnx')
    parser.add_argument('--yolo_pt_path', type=str, default='./yolov8n-face.pt')
    parser.add_argument('--output_dir', type=str, default='./output_videos')
    parser.add_argument('--confidence_threshold', type=float, default=0.5)
    parser.add_argument('--nms_threshold', type=float, default=0.4)
    parser.add_argument('--debug_dir', type=str, default='./debug_faces')
    parser.add_argument('--frame_skip', type=int, default=2)
    parser.add_argument('--resize_width', type=int, default=640)
    parser.add_argument('--resize_height', type=int, default=480)
    parser.add_argument('--display_width', type=int, default=960)
    parser.add_argument('--max_log_size_mb', type=int, default=100)
    parser.add_argument('--max_disk_usage_percent', type=float, default=90)
    parser.add_argument('--excel_batch_size', type=int, default=100)
    parser.add_argument('--min_box_size', type=int, default=100)
    parser.add_argument('--max_box_size', type=int, default=600)
    parser.add_argument('--reconnect_delay', type=int, default=5)
    parser.add_argument('--yaw_threshold', type=float, default=30)
    parser.add_argument('--pitch_threshold', type=float, default=20)
    parser.add_argument('--roll_threshold', type=float, default=30)
    return parser.parse_args()

def process_stream(rtsp_url, emotion_session, yolo_model, transform, output_dir, debug_dir, confidence_threshold, nms_threshold, frame_skip, resize_width, resize_height, display_width, max_log_size_mb, max_disk_usage_percent, excel_batch_size, min_box_size, max_box_size, reconnect_delay, yaw_threshold, pitch_threshold, roll_threshold):
    global shutdown_flag
    cap = cv2.VideoCapture(0, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print(f"[Error] Cannot open RTSP stream: {rtsp_url}")
        return

    display_height = int(display_width * 9 / 16)  # Tỷ lệ 16:9
    scale_display_x = display_width / resize_width
    scale_display_y = display_height / resize_height
    output_dir = os.path.join(output_dir, 'realtime')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)
    print(f"Debug directory: {debug_dir}")

    excel_path = os.path.join(output_dir, "realtime_log.xlsx")
    if not os.path.exists(excel_path):
        create_excel_log(excel_path)
    excel_data = []
    emotion_input_name = emotion_session.get_inputs()[0].name
    frame_count = 0
    no_face_frames = 0
    inference_time = 0.0
    start_time = time.time()
    last_resource_check = start_time
    last_face_boxes = []
    last_pred_labels = []
    last_confidences = []
    fps_times = []

    while not shutdown_flag:
        if time.time() - last_resource_check > 300:
            disk_usage = psutil.disk_usage(output_dir)
            if disk_usage.percent > max_disk_usage_percent:
                print(f"[Warning] Disk usage exceeds {max_disk_usage_percent}%: {disk_usage.percent:.2f}%")
                excel_files = sorted([f for f in os.listdir(output_dir) if f.endswith('.xlsx')], 
                                     key=lambda x: os.path.getctime(os.path.join(output_dir, x)))
                if excel_files:
                    oldest_excel = os.path.join(output_dir, excel_files[0])
                    os.remove(oldest_excel)
                    print(f"Deleted oldest Excel file: {oldest_excel}")
            print(f"CPU usage: {psutil.cpu_percent()}%, Memory usage: {psutil.virtual_memory().percent}%")
            last_resource_check = time.time()

        if frame_count % 1000 == 0 and frame_count > 0:
            print(f"Memory cleanup at frame {frame_count}")
            cap.release()
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                print(f"[Error] Cannot reopen RTSP stream: {rtsp_url}")
                time.sleep(reconnect_delay)
                continue

        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            print(f"Frame {frame_count} - Failed to read or invalid frame, reconnecting...")
            cap.release()
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                print(f"[Error] Cannot reopen RTSP stream: {rtsp_url}")
                time.sleep(reconnect_delay)
                continue
            continue

        frame_height, frame_width = frame.shape[:2]
        scale_x = frame_width / resize_width
        scale_y = frame_height / resize_height
        print(f"Frame {frame_count} - Frame size: width={frame_width}, height={frame_height}")
        print(f"Frame {frame_count} - Processing scale: x={scale_x:.3f}, y={scale_y:.3f}")

        frame_count += 1
        print(f"Frame {frame_count} - Read success")
        
        frame_display = frame.copy()
        frame_display = cv2.resize(frame_display, (display_width, display_height))

        # Tính FPS
        frame_start_time = time.time()
        fps_times.append(frame_start_time)
        if len(fps_times) > 10:  # Giữ 10 frame gần nhất để tính FPS trung bình
            fps_times.pop(0)
        fps = len(fps_times) / (fps_times[-1] - fps_times[0]) if len(fps_times) > 1 else 0
        cv2.putText(frame_display, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        if frame_count % frame_skip == 0:
            timestamp_frame = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            process_start = time.time()

            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, (resize_width, resize_height))
                results = yolo_model(frame_resized, conf=confidence_threshold, iou=nms_threshold, verbose=False)
            except Exception as e:
                print(f"Frame {frame_count} - Error in YOLO inference: {e}")
                if last_face_boxes:
                    for (x1, y1, x2, y2), label, confidence in zip(last_face_boxes, last_pred_labels, last_confidences):
                        x1_d, y1_d, x2_d, y2_d = map(int, [x1 * scale_display_x, y1 * scale_display_y, x2 * scale_display_x, y2 * scale_display_y])
                        x1_d, y1_d = max(x1_d, 0), max(y1_d, 0)
                        x2_d, y2_d = min(x2_d, display_width), min(y2_d, display_height)
                        print(f"Frame {frame_count} - Display box: ({x1_d},{y1_d},{x2_d},{y2_d})")
                        cv2.rectangle(frame_display, (x1_d, y1_d), (x2_d, y2_d), (0, 255, 0), 2)
                        cv2.putText(frame_display, f"{label} ({confidence:.2f})", (x1_d, y1_d - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                else:
                    print(f"Frame {frame_count} - No valid face boxes to display")
                cv2.imshow('Face Detection', frame_display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    shutdown_flag = True
                    break
                continue

            face_boxes = []
            confidences = []
            pred_labels = []
            faces_detected = False

            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                print(f"Frame {frame_count} - Raw YOLO boxes: {boxes}")
                print(f"Frame {frame_count} - Scores: {scores}")

                if len(boxes) > 0:
                    for i, (box, score) in enumerate(zip(boxes, scores)):
                        x1, y1, x2, y2 = map(int, [box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y])
                        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, frame_width), min(y2, frame_height)
                        if x2 <= x1 or y2 <= y1:
                            print(f"Frame {frame_count} - Invalid box: {box}")
                            continue

                        box_width = x2 - x1
                        box_height = y2 - y1
                        if box_width < min_box_size or box_height < min_box_size or box_width > max_box_size or box_height > max_box_size:
                            print(f"Frame {frame_count} - Box size out of range: width={box_width}, height={box_height}")
                            continue

                        # Tính góc đầu từ YOLO box
                        yaw, pitch, roll = calculate_head_pose([x1, y1, x2, y2], frame_width, frame_height)
                        print(f"Frame {frame_count} - Head pose: Yaw={yaw:.2f}, Pitch={pitch:.2f}, Roll={roll:.2f}")

                        face_img = frame_rgb[y1:y2, x1:x2]
                        if face_img.size == 0:
                            print(f"Frame {frame_count} - Empty face crop: {box}")
                            continue

                        faces_detected = True
                        face_img_pil = Image.fromarray(face_img)

                        # Kiểm tra ngưỡng góc đầu
                        if abs(yaw) > yaw_threshold or abs(pitch) > pitch_threshold or abs(roll) > roll_threshold:
                            pred_label = 'neutral'
                            print(f"Frame {frame_count} - Emotion set to neutral due to head pose: Yaw={yaw:.2f}, Pitch={pitch:.2f}, Roll={roll:.2f}")
                        else:
                            try:
                                input_tensor = transform(face_img_pil).unsqueeze(0).numpy()
                                outputs = emotion_session.run(None, {emotion_input_name: input_tensor})
                                output = next(o for o in outputs if o.shape[1] == len(full_classes))
                                print(f"Frame {frame_count} - Emotion output: {output}")
                                pred_index = np.argmax(output, axis=1)[0]
                                pred_label = full_classes[pred_index]
                            except Exception as e:
                                print(f"Frame {frame_count} - Error in emotion inference: {e}")
                                continue

                        os.makedirs(os.path.join(debug_dir, pred_label), exist_ok=True)
                        debug_path = os.path.join(debug_dir, pred_label, f"realtime_frame_{frame_count}_face_{i}_{pred_label}.jpg")
                        face_img_pil.save(debug_path)

                        face_boxes.append((box[0], box[1], box[2], box[3]))
                        confidences.append(float(score))
                        pred_labels.append(pred_label)

                        excel_data.append({
                            'Frame_ID': frame_count,
                            'Timestamp': timestamp_frame,
                            'Bounding_Box_X1': x1,
                            'Bounding_Box_Y1': y1,
                            'Bounding_Box_X2': x2,
                            'Bounding_Box_Y2': y2,
                            'Emotion_Label': pred_label,
                            'Confidence': float(score),
                            'Yaw': yaw,
                            'Pitch': pitch,
                            'Roll': roll,
                            'Debug_Image': debug_path
                        })
                        print(f"Frame {frame_count} - Detected face: Box ({x1},{y1},{x2},{y2}), "
                              f"Emotion: {pred_label}, Confidence: {score:.2f}, Debug Image: {debug_path}")

                        x1_d, y1_d, x2_d, y2_d = map(int, [box[0] * scale_display_x, box[1] * scale_display_y, box[2] * scale_display_x, box[3] * scale_display_y])
                        x1_d, y1_d = max(x1_d, 0), max(y1_d, 0)
                        x2_d, y2_d = min(x2_d, display_width), min(y2_d, display_height)
                        print(f"Frame {frame_count} - YOLO box: {box}")
                        print(f"Frame {frame_count} - Display box: ({x1_d},{y1_d},{x2_d},{y2_d})")
                        cv2.rectangle(frame_display, (x1_d, y1_d), (x2_d, y2_d), (0, 255, 0), 2)
                        cv2.putText(frame_display, f"{pred_label} ({score:.2f})", (x1_d, y1_d - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            if faces_detected:
                print(f"Frame {frame_count} - Detected {len(face_boxes)} faces")
                last_face_boxes = face_boxes
                last_pred_labels = pred_labels
                last_confidences = confidences
                if len(excel_data) >= excel_batch_size:
                    update_excel_log(excel_path, excel_data)
                    excel_data.clear()
            else:
                no_face_frames += 1
                last_face_boxes = []
                last_pred_labels = []
                last_confidences = []
                print(f"Frame {frame_count} - No faces detected, cleared last face boxes")

            inference_time += time.time() - process_start
            print(f"Frame {frame_count} - Inference time: {inference_time:.3f}s")

        if last_face_boxes:
            for (x1, y1, x2, y2), label, confidence in zip(last_face_boxes, last_pred_labels, last_confidences):
                x1_d, y1_d, x2_d, y2_d = map(int, [x1 * scale_display_x, y1 * scale_display_y, x2 * scale_display_x, y2 * scale_display_y])
                x1_d, y1_d = max(x1_d, 0), max(y1_d, 0)
                x2_d, y2_d = min(x2_d, display_width), min(y2_d, display_height)
                print(f"Frame {frame_count} - Display box: ({x1_d},{y1_d},{x2_d},{y2_d})")
                cv2.rectangle(frame_display, (x1_d, y1_d), (x2_d, y2_d), (0, 255, 0), 2)
                cv2.putText(frame_display, f"{label} ({confidence:.2f})", (x1_d, y1_d - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        else:
            print(f"Frame {frame_count} - No valid face boxes to display")

        cv2.imshow('Face Detection', frame_display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            shutdown_flag = True
            break

        if os.path.exists(excel_path) and os.path.getsize(excel_path) / (1024 * 1024) > max_log_size_mb:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            excel_path = os.path.join(output_dir, f"realtime_log_{timestamp}.xlsx")
            create_excel_log(excel_path)
            print(f"Created new Excel log due to size limit: {excel_path}")
            if excel_data:
                update_excel_log(excel_path, excel_data)
                excel_data.clear()

    if excel_data:
        update_excel_log(excel_path, excel_data)

    elapsed_time = time.time() - start_time
    if frame_count > 0 and elapsed_time > 0:
        fps_avg = frame_count / elapsed_time
        print(f"⚡ Average FPS: {fps_avg:.2f}")
    print(f"🚫 Frames with no faces: {no_face_frames}")
    print(f"✅ Total frames processed: {frame_count}")

    cap.release()
    cv2.destroyAllWindows()

def main():
    global shutdown_flag
    signal.signal(signal.SIGINT, signal_handler)

    args = parse_args()

    print(f"Checking model files...")
    if not os.path.exists(args.onnx_path):
        print(f"[Error] ONNX model not found: {args.onnx_path}")
        return
    if not os.path.exists(args.yolo_pt_path):
        print(f"[Error] YOLO model not found: {args.yolo_pt_path}")
        return
    print(f"ONNX model found: {args.onnx_path}")
    print(f"YOLO model found: {args.yolo_pt_path}")

    onnx_int32_path = args.onnx_path.replace('.onnx', '_int32.onnx')
    if not convert_onnx_to_int32(args.onnx_path, onnx_int32_path):
        print(f"[Error] Failed to convert ONNX model to INT32, falling back to original model")
        onnx_int32_path = args.onnx_path

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory created/checked at: {args.output_dir}")

    available_providers = ort.get_available_providers()
    print(f"Available providers: {available_providers}")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    selected_provider = None
    for provider in providers:
        if provider in available_providers:
            try:
                print(f"Attempting to initialize ONNX session with {provider}...")
                emotion_session = ort.InferenceSession(onnx_int32_path, providers=[provider])
                selected_provider = provider
                print(f"ONNX session initialized with {provider}")
                break
            except Exception as e:
                print(f"[Error] Failed to initialize ONNX session with {provider}: {e}")
                continue
    if not selected_provider:
        print("[Error] Could not initialize ONNX session with any provider")
        return

    print(f"YOLO CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("[Error] CUDA not available for YOLO")
        return

    try:
        yolo_model = YOLO(args.yolo_pt_path)
        yolo_model.to('cuda')
        print("YOLO model initialized successfully")
    except Exception as e:
        print(f"[Error] Failed to initialize YOLO model: {e}")
        return

    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print(f"\nProcessing RTSP stream: {args.rtsp_url}")

    while not shutdown_flag:
        try:
            process_stream(
                args.rtsp_url, emotion_session, yolo_model, transform, args.output_dir,
                args.debug_dir, args.confidence_threshold, args.nms_threshold,
                args.frame_skip, args.resize_width, args.resize_height, args.display_width,
                args.max_log_size_mb, args.max_disk_usage_percent, args.excel_batch_size,
                args.min_box_size, args.max_box_size, args.reconnect_delay,
                args.yaw_threshold, args.pitch_threshold, args.roll_threshold
            )
        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in main, shutting down...")
            shutdown_flag = True
            break
        except Exception as e:
            print(f"[Error] Stream processing failed: {e}. Restarting in {args.reconnect_delay} seconds...")
            time.sleep(args.reconnect_delay)
            continue

if __name__ == '__main__':
    main()
