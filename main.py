import cv2
from ultralytics import YOLO
import streamlit as st
import time
import numpy as np
import tempfile

st.title("Yolo8 - Streamlit - OpenCV")

st.sidebar.header("menu")
model_name = st.sidebar.selectbox('choose a Yolo models', ['yolov8n.pt', 'yolov11n.pt'])
conf_value = st.sidebar.slider('точность: ', 0.10, 0.95, 0.5, 0.05)
type_button = st.sidebar.radio('Режим работы: ', ["Фото", "Видео", "Камера"])
start_button = st.sidebar.button('Start')

model = YOLO(model_name)
all_classes = list(model.names.values())
select_classes = st.sidebar.multiselect('choose a classes for detection', all_classes, default=['person', 'airplane'])

st.sidebar.info(f'выбрано классов: {len(all_classes)}')

def check_frame(frame):
    result = model(frame, stream=True,conf=conf_value, verbose=False)
    counts = {}
    for i in result:
        for n in i.boxes:
            cls =int(n.cls[0])
            label = model.names[cls]
            conf = round(float(n.conf[0]), 2)
            counts[label] = counts.get(label, 0) + 1

            if label not in select_classes:
                continue

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x,y), (w,h), (0,255,0), 2)
            cv2.putText(frame, f'{label}, {conf*100}%', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    return frame, counts



if type_button == 'Фото':
    image_file = st.file_uploader("upload images", type=['png', 'jpg', 'jpeg'])
    if image_file and start_button:
        image_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        frame_class, counts = check_frame(frame)
        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, caption='result YOLO model', use_container_width=True)
        st.write(f'object detection: {sum(counts.values())}')
        st.json(counts)
elif type_button == 'Видео':
    video_file = st.file_uploader("upload video", type=['mp4'])
    if video_file and start_button:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(video_file.read())
        cap = cv2.VideoCapture(temp_file.name)

        check_video = st.empty()
        total_counts = {}
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_class, counts = check_frame(frame)
            frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
            check_video.image(frame_rgb)

            for k, v in counts.items():
                total_counts[k] = total_counts.get(k, 0) + v

        cap.release()
        st.write(f'all object: {sum(total_counts.values())}')
        st.json(total_counts)

elif type_button == 'Камера':
    cap = cv2.VideoCapture(0)
    start_fps = 0
    check_video = st.empty()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning('Камера недоступна')
            break
        frame_class, counts = check_frame(frame)
        end_fps = time.time()
        fps = 1 / (end_fps - start_fps) if start_fps != 0 else 0
        start_fps = end_fps

        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        check_video.image(frame_rgb)

        info_video = st.empty()
        info_video.markdown(
            f"""FPS: {fps:.2f}, 
            object: {sum(counts.values())}, 
            class {','.join([f'{k}, {v}' for k, v in counts.items()])}"""
        )


    cap.release()

else:
    st.info('выберитке режим, классы и нажмите запустить')
