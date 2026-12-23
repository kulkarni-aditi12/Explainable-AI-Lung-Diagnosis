from tensorflow.keras.models import load_model

model = load_model(
    "models/lungai_hybrid_final_best.keras"
)

print("\nLAST 60 LAYERS:\n")

for i, layer in enumerate(model.layers[-60:]):
    print(
        i - 60,
        layer.name,
        layer.output.shape
    )