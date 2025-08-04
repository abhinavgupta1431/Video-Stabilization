import cv2
import numpy as np
import time

def record_webcam(output_file='input_video.avi', duration = 10, fps = 20, resolution = (640,480)):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_file, fourcc, fps, resolution)
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        cv2.imshow('Recording (Press ESC to stop)', frame)
        if cv2.waitKey(1) == 27:
            break
        if (time.time() - start_time) > duration:
            break
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    return True

def moving_average(curve, radius=5):
    window_size = 2*radius + 1
    curve_padded = np.pad(curve, (radius, radius), mode = 'edge')
    curve_smoothed = np.convolve(curve_padded, np.ones(window_size)/window_size, mode = 'valid')
    return curve_smoothed

def smooth_trajectory(trajectory, radius=5):
    smoothed = np.copy(trajectory)
    for i in range(trajectory.shape[1]):
        smoothed[:,i] = moving_average(trajectory[:,i], radius)
    return smoothed

def fix_border(frame):
    s = frame.shape
    T = cv2.getRotationMatrix2D((s[1]/2, s[0]/2), 0, 1.04)
    frame = cv2.warpAffine(frame, T, (s[1], s[0]))
    return frame

def stabilize_video(input_file='input_video.avi', output_file = 'stabilized_output.avi', smoothing_radius=30):
    cap = cv2.VideoCapture(input_file)
    ret, prev = cap.read()
    if not ret:
        return False
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    w = int (cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    transforms = []
    while True:
        ret, curr = cap.read()
        if not ret :
            break
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel = 0.01, minDistance=30, blockSize=3)
        if prev_pts is None:
            transforms.append([0,0,0])
            prev_gray = curr_gray
            continue
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
        valid_prev_pts = prev_pts[status == 1]
        valid_curr_pts = curr_pts[status == 1]
        m, _ = cv2.estimateAffinePartial2D(valid_prev_pts, valid_curr_pts)
        if m is None:
            m = np.eye(2, 3)
        dx = m[0,2]
        dy = m[1,2]
        da = np.arctan2(m[1, 0], m[0, 0])
        transforms.append([dx, dy, da])
        prev_gray = curr_gray
    transforms = np.array(transforms)
    trajectory = np.cumsum(transforms, axis =0)
    smoothed_trajectory = smooth_trajectory(trajectory, radius=smoothing_radius)
    difference = smoothed_trajectory - trajectory
    transforms_smooth = transforms + difference
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, frame = cap.read()
    idx = 0
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_file, fourcc, fps, (w,h))
    while ret and idx < len(transforms_smooth):
        dx = transforms_smooth[idx, 0]
        dy = transforms_smooth[idx, 1]
        da = transforms_smooth[idx, 2]
        m = np.zeros((2,3), np.float32)
        m[0,0] = np.cos(da)
        m[0,1] = -np.sin(da)
        m[1,0] = np.sin(da)
        m[1,1] = np.cos(da)
        m[0,2] = dx
        m[1,2] = dy
        stabilized_frame = cv2.warpAffine(frame, m, (w, h))
        stabilized_frame = fix_border(stabilized_frame)
        out.write(stabilized_frame)
        cv2.imshow('Stabilized Video' , stabilized_frame)
        if cv2.waitKey(10) == 27:
            break
        ret, frame = cap.read()
        idx +=1
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    return True

def main():
    if record_webcam(duration=10):
        stabilize_video()

if __name__ == "__main__":
    main()
