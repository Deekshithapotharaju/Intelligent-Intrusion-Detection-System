from ensemble_predict import ensemble_predict

pred, conf = ensemble_predict("cicids_processed.csv")

print("Sample Predictions:")
for i in range(5):
    label = "ATTACK" if pred[i] == 1 else "NORMAL"
    print(f"{label} | Confidence: {conf[i]*100:.2f}%")
