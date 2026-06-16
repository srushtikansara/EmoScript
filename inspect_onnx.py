import onnxruntime as ort
import numpy as np
import cv2
import sys
import os

model_path = "emnist_cnn.onnx"
if not os.path.exists(model_path):
    print(f"ERROR: {model_path} not found. Run from project directory.")
    sys.exit(1)

sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

print("=== ONNX MODEL INSPECTION ===")
print()
print("INPUTS:")
for inp in sess.get_inputs():
    print(f"  name='{inp.name}'  shape={inp.shape}  dtype={inp.type}")

print()
print("OUTPUTS:")
for out in sess.get_outputs():
    print(f"  name='{out.name}'  shape={out.shape}  dtype={out.type}")

print()

# Test 1: all-zeros (pure black canvas)
zeros = np.zeros((1,1,28,28), dtype=np.float32)
out_zeros = sess.run(None, {sess.get_inputs()[0].name: zeros})[0][0]
probs_z = np.exp(out_zeros - out_zeros.max())
probs_z /= probs_z.sum()
top3_z = probs_z.argsort()[::-1][:3]
ALPHA = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
print(f"All-zeros input top3: {[(ALPHA[i], f'{probs_z[i]*100:.1f}%') for i in top3_z]}")
print(f"  (should be near-uniform ~3.8% each, or random noise)")

# Test 2: white rectangle in center (like a blob)
blob = np.zeros((1,1,28,28), dtype=np.float32)
blob[0,0,8:20,8:20] = 1.0
# normalize it
m, s = blob.mean(), blob.std()
blob_norm = (blob - m) / (s + 1e-6)
out_blob = sess.run(None, {sess.get_inputs()[0].name: blob_norm})[0][0]
probs_b = np.exp(out_blob - out_blob.max())
probs_b /= probs_b.sum()
top3_b = probs_b.argsort()[::-1][:3]
print(f"White blob input top3: {[(ALPHA[i], f'{probs_b[i]*100:.1f}%') for i in top3_b]}")

# Test 3: draw a simple letter I (just vertical line) - very distinctive
letter_i = np.zeros((28,28), dtype=np.uint8)
cv2.line(letter_i, (14,4), (14,24), 255, 2)
float_i = letter_i.astype(np.float32)/255.0
# with EMNIST fixed stats
norm_fixed = (float_i - 0.1736) / 0.3317
tensor_fixed = norm_fixed[np.newaxis,np.newaxis,:,:]
out_i_fixed = sess.run(None, {sess.get_inputs()[0].name: tensor_fixed.astype(np.float32)})[0][0]
probs_if = np.exp(out_i_fixed - out_i_fixed.max()); probs_if /= probs_if.sum()
top3_if = probs_if.argsort()[::-1][:3]
print(f"\nSynthetic 'I' (vertical line), EMNIST fixed norm top3: {[(ALPHA[i], f'{probs_if[i]*100:.1f}%') for i in top3_if]}")

# with adaptive stats
m2, s2 = float_i.mean(), float_i.std()
norm_adap = (float_i - m2) / (s2 + 1e-6)
tensor_adap = norm_adap[np.newaxis,np.newaxis,:,:]
out_i_adap = sess.run(None, {sess.get_inputs()[0].name: tensor_adap.astype(np.float32)})[0][0]
probs_ia = np.exp(out_i_adap - out_i_adap.max()); probs_ia /= probs_ia.sum()
top3_ia = probs_ia.argsort()[::-1][:3]
print(f"Synthetic 'I' (vertical line), adaptive norm top3:    {[(ALPHA[i], f'{probs_ia[i]*100:.1f}%') for i in top3_ia]}")

# Test 4: draw a synthetic O (circle)
letter_o = np.zeros((28,28), dtype=np.uint8)
cv2.circle(letter_o, (14,14), 10, 255, 2)
float_o = letter_o.astype(np.float32)/255.0
norm_o = (float_o - 0.1736)/0.3317
out_o = sess.run(None, {sess.get_inputs()[0].name: norm_o[np.newaxis,np.newaxis].astype(np.float32)})[0][0]
probs_o = np.exp(out_o - out_o.max()); probs_o /= probs_o.sum()
top3_o = probs_o.argsort()[::-1][:3]
print(f"Synthetic 'O' (circle), EMNIST norm top3:   {[(ALPHA[i], f'{probs_o[i]*100:.1f}%') for i in top3_o]}")

# Test 5: check if the model is even working - test with random noise
np.random.seed(42)
noise = np.random.randn(1,1,28,28).astype(np.float32)
out_n = sess.run(None, {sess.get_inputs()[0].name: noise})[0][0]
probs_n = np.exp(out_n - out_n.max()); probs_n /= probs_n.sum()
print(f"\nRandom noise top3: {[(ALPHA[i], f'{probs_n[i]*100:.1f}%') for i in probs_n.argsort()[::-1][:3]]}")
print(f"Max prob on noise: {probs_n.max()*100:.1f}% (should be ~4-15% for a working model)")
print()

# Verdict
if probs_n.max() > 0.5:
    print("WARNING: Model is over-confident on random noise — may be broken/degenerate")
elif probs_if[top3_if[0]] > 0.3 and ALPHA[top3_if[0]] in ('I','L','1'):
    print("Model working correctly: I predicted as I or L on synthetic input")
else:
    print(f"Model top prediction for synthetic I: {ALPHA[top3_if[0]]} — unexpected")
    print("This suggests the model may have a quality issue or input mismatch")