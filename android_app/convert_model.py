"""Convert the recommended distilled model (.keras) to TensorFlow Lite for the Android app, and check it gives the
same predictions as the Keras model on the 30 held-out field test images. Run from the project root:
    ~/citri_env/bin/python android_app/convert_model.py
Writes android_app/app/src/main/assets/citridistill_agrivision_l5.tflite (not committed: model weights stay local).
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.getcwd())
import numpy as np, tensorflow as tf, keras, predict

m = keras.models.load_model(str(predict.DEFAULT_MODEL))
tfl = tf.lite.TFLiteConverter.from_keras_model(m).convert()
out = "android_app/app/src/main/assets/citridistill_agrivision_l5.tflite"
os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "wb").write(tfl)
files, y = predict.field_test_split()
X = np.stack([predict.load_image(f) for f in files])
it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
pt = []
for x in X:
    it.set_tensor(i_d["index"], x[None]); it.invoke(); pt.append(it.get_tensor(o_d["index"])[0])
pt, pk = np.array(pt), m.predict(X, verbose=0)
print(f"wrote {out} ({len(tfl) / 1024:.0f} KB); max prob difference vs Keras {np.abs(pk - pt).max():.2e}; "
      f"same class on all {len(y)}: {(pk.argmax(1) == pt.argmax(1)).all()}; TFLite test accuracy {(pt.argmax(1) == y).mean():.4f}")
