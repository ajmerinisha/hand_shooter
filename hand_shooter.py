import cv2
import mediapipe as mp
import numpy as np
import random
import time

# -----------------------------
# Game Configuration
# -----------------------------
WIDTH = 900
HEIGHT = 600
ENEMY_SPEED = 5
BULLET_SPEED = 15
SPAWN_RATE = 60   # frames
FIST_THRESHOLD = 0.15  # fist detection threshold


# -----------------------------
# MediaPipe Hand Setup
# -----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils


# -----------------------------
# Helper Functions
# -----------------------------
def is_fist(hand_landmarks):
    """
    Detect if hand is making a fist
    (distance between finger tips and palm)
    """
    tips = [8, 12, 16, 20]
    palm = hand_landmarks.landmark[0]

    closed = 0

    for tip in tips:
        fingertip = hand_landmarks.landmark[tip]
        dist = np.sqrt(
            (fingertip.x - palm.x) ** 2 +
            (fingertip.y - palm.y) ** 2
        )
        if dist < FIST_THRESHOLD:
            closed += 1

    return closed >= 3   # fist if 3+ fingers closed


# -----------------------------
# Game Classes
# -----------------------------
class Bullet:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    
    def update(self):
        self.x += BULLET_SPEED


class Enemy:
    def __init__(self):
        self.x = WIDTH + 50
        self.y = random.randint(50, HEIGHT - 50)
        self.size = random.randint(40, 65)
        self.color = (0, 0, 255)

    def update(self):
        self.x -= ENEMY_SPEED


# -----------------------------
# MAIN GAME LOOP
# -----------------------------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, WIDTH)
    cap.set(4, HEIGHT)

    bullets = []
    enemies = []
    score = 0
    frame_count = 0
    last_shot = 0

    gun_y = HEIGHT // 2

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)  # mirror
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        # ------------------------------------
        # HAND DETECTION
        # ------------------------------------
        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                # Gun position = y of index finger
                index_finger = handLms.landmark[8]
                gun_y = int(index_finger.y * HEIGHT)

                # Detect fist → shoot
                if is_fist(handLms):
                    if time.time() - last_shot > 0.3:  # fire rate limit
                        bullets.append(Bullet(80, gun_y))
                        last_shot = time.time()

        # ------------------------------------
        # SPAWN ENEMIES
        # ------------------------------------
        if frame_count % SPAWN_RATE == 0:
            enemies.append(Enemy())

        # ------------------------------------
        # UPDATE BULLETS
        # ------------------------------------
        for b in bullets:
            b.update()
        bullets = [b for b in bullets if b.x < WIDTH + 100]

        # ------------------------------------
        # UPDATE ENEMIES
        # ------------------------------------
        for e in enemies:
            e.update()

        # ------------------------------------
        # COLLISION DETECTION
        # ------------------------------------
        enemies_to_remove = []
        bullets_to_remove = []

        for i, e in enumerate(enemies):
            for j, b in enumerate(bullets):
                if abs(b.x - e.x) < e.size and abs(b.y - e.y) < e.size:
                    enemies_to_remove.append(i)
                    bullets_to_remove.append(j)
                    score += 10

        enemies = [e for idx, e in enumerate(enemies) if idx not in enemies_to_remove]
        bullets = [b for idx, b in enumerate(bullets) if idx not in bullets_to_remove]

        # ------------------------------------
        # DRAW ELEMENTS
        # ------------------------------------
        # Gun
        cv2.circle(frame, (80, gun_y), 25, (255, 255, 0), -1)

        # Bullets
        for b in bullets:
            cv2.circle(frame, (int(b.x), int(b.y)), 10, (0, 255, 255), -1)

        # Enemies
        for e in enemies:
            cv2.circle(frame, (int(e.x), int(e.y)), e.size, e.color, -1)

            # Game over if enemy touches left side
            if e.x < 50:
                cv2.putText(frame, "GAME OVER!", (300, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                cv2.putText(frame, f"Score: {score}", (350, 380),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
                cv2.imshow("Hand Shooter", frame)
                cv2.waitKey(3000)
                cap.release()
                cv2.destroyAllWindows()
                return

        # Score Display
        cv2.putText(frame, f"Score: {score}", (650, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        cv2.imshow("Hand Shooter", frame)
        frame_count += 1

        # Exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


main()
