import datetime
import random

import cv2
import numpy as np
import mediapipe as mp
from google.protobuf.json_format import MessageToDict

height, width = 720, 1280
img = np.zeros((height, width, 3), dtype=np.uint8)
cv2.imshow('Video', img)
cv2.waitKey(1)

import asyncio
import logging
import threading
import time
import json
from queue import Queue
from go2_webrtc_driver.webrtc_driver import Go2WebRTCConnection, WebRTCConnectionMethod
from aiortc import MediaStreamTrack

# Command ids

SIT = 1009
STAND_UP = 1004
HELLO = 1016
STRETCH = 1017
POSE = 1028
BACKFLIP = 1044
CONTENT = 1020
EULER = 1007


logging.basicConfig(level=logging.FATAL)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def classify_gesture(landmarks):
    y_coords = [lm.y for lm in landmarks]
    spread = max(y_coords) - min(y_coords)
    return "Open" if spread > 0.25 else "Closed"

def generate_id():
    return int(
        datetime.datetime.now().timestamp() * 1000 % 2147483648
    ) + random.randint(0, 999)

async def send_command(command_id, conn: Go2WebRTCConnection):

    command = {
        "header": {"identity": {"id": generate_id(), "api_id": command_id}},
        "parameter": json.dumps(command_id),
    }

    try:
        print("Sending command: {}".format(command))
        await conn.datachannel.pub_sub.publish(topic="rt/api/sport/request", data=command)
    except Exception as e:
        logging.error(e)


def main():
    frame_queue = Queue()


    # conn = cv2.VideoCapture(0)
    conn = Go2WebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip="192.168.1.158")
    # conn = Go2WebRTCConnection(WebRTCConnectionMethod.LocalSTA, serialNumber="B42D2000XXXXXXXX")
    # conn = Go2WebRTCConnection(WebRTCConnectionMethod.Remote, serialNumber="B42D2000XXXXXXXX", username="email@gmail.com", password="pass")
    # conn = Go2WebRTCConnection(WebRTCConnectionMethod.LocalAP)

    async def recv_camera_stream(track: MediaStreamTrack):

        gesture_start_time=None
        command_sent=False

        dog_state="STAND"
        nonlocal c_img

        while True:
            frame = await track.recv()
            c_img = frame.to_ndarray(format="bgr24")

            img_rgb = cv2.cvtColor(c_img, cv2.COLOR_BGR2RGB)
            result = hands.process(img_rgb)

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:

                    h: str | None = None

                    for idx, handedness in enumerate(result.multi_handedness):
                        h = str(handedness)
                        if h[-9] == "R":
                            h = "Right"
                        else: h = "Left"
                        cv2.putText(c_img, f"Hand: {h}", (10, 700), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    gesture = classify_gesture(hand_landmarks.landmark)
                    mp_drawing.draw_landmarks(c_img, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                              mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                                              mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2))

                    cv2.putText(c_img, f"Gesture: {gesture}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    if gesture == "Open":
                        if gesture_start_time is None:
                            gesture_start_time = time.time()
                            command_sent = False

                        elapsed = time.time() - gesture_start_time

                        if elapsed < 2.0:
                            countdown = 2.0 - elapsed
                            cv2.putText(c_img, f"Countdown: {round(countdown, 2)} s", (50, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                        if elapsed >= 2.0 and not command_sent:

                            if h == "Left":
                                if dog_state == "SIT": asyncio.create_task(send_command(STAND_UP, conn))

                                else:
                                    asyncio.create_task(send_command(1033, conn))

                            if dog_state == "STAND" and h == "Right":
                                asyncio.create_task(send_command(SIT, conn))
                                dog_state = "SIT"
                            elif dog_state == "SIT" and h == "Right":
                                asyncio.create_task(send_command(STAND_UP, conn))
                                dog_state = "STAND"
                            command_sent = True

                    else:
                        gesture_start_time = None
                        command_sent = False

            frame_queue.put(c_img)

    def run_asyncio_loop(event_loop):
        asyncio.set_event_loop(event_loop)
        async def setup():
            try:
                await conn.connect()

                conn.video.switchVideoChannel(True)

                conn.video.add_track_callback(recv_camera_stream)
            except Exception as e:
                logging.error(f"Error in WebRTC connection: {e}")

        event_loop.run_until_complete(setup())
        event_loop.run_forever()

    loop = asyncio.new_event_loop()

    asyncio_thread = threading.Thread(target=run_asyncio_loop, args=(loop,))
    asyncio_thread.start()

    try:
        while True:
            if not frame_queue.empty():
                c_img = frame_queue.get()

                cv2.imshow('Video', c_img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                time.sleep(0.01)
    finally:
        cv2.destroyAllWindows()
        hands.close()
        # Stop the asyncio event loop
        loop.call_soon_threadsafe(loop.stop)
        asyncio_thread.join()

if __name__ == "__main__":
    main()
