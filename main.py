import cv2 as cv
from ultralytics import YOLO
import os
import time
import threading
import asyncio


'''picture_model = YOLO('./yolo11l-obb.pt')

def photo_prediction(model):
    for i in os.listdir('./test_imgs'):
        img_path = os.path.join('./test_imgs', i)
        img = cv.imread(img_path)
        print(img.shape)
        while img.shape[0] >= 900 or img.shape[1] >= 1500:
            img = cv.resize(img, (img.shape[1]//2, img.shape[0]//2))
        results = model.predict(img)
        image = results[0].plot()
        cv.imshow('image', image)
        cv.waitKey(0)
        cv.destroyAllWindows()

photo_prediction(picture_model)'''




frame = None
stop_signal = False
frame_ready = False

def read_frames(video_path):
    global frame_ready, stop_signal, frame

    cap = cv.VideoCapture(video_path, cv.CAP_FFMPEG)
    while True:
        ret, f = cap.read()
        if not ret:
            stop_signal = True
            break
        frame = cv.resize(f, (800, 600), interpolation=cv.INTER_AREA)
        frame_ready = True
        time.sleep(0.005)

    cap.release()




frame_count = 0
video_model = YOLO('./yolo11s-obb.pt')
async def predict_segment_video(model):
    global stop_signal, frame_ready, frame_count, start

    start = time.perf_counter()

    while not stop_signal:
        if frame_ready:
            frame_ready = False
            frame_count += 1
            if frame_count % 10 == 0:
                continue

            results = model.predict(frame)
            image = results[0].plot()
            cv.imshow('image', image)

            if cv.waitKey(1) & 0xFF == 27:
                break

            await asyncio.sleep(0.001)


    cv.destroyAllWindows()



def main():
    video_path = './vid_01.mp4'
    frame_reader = threading.Thread(target=read_frames, args=(video_path,))
    frame_reader.start()

    asyncio.run(predict_segment_video(video_model))
    end = time.perf_counter()
    print(f'total time {end-start}')



if __name__ == '__main__':
    main()




