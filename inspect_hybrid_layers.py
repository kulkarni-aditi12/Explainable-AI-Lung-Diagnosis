import tensorflow as tf

model = tf.keras.models.load_model(
    r"models\lungai_hybrid_channel_attention_best.keras",
    compile=False,
    safe_mode=False
)

print("\n" + "=" * 80)
print("HYBRID MODEL LAYERS")
print("=" * 80)

for i, layer in enumerate(model.layers):
    print(
        f"{i}: "
        f"{layer.name} | "
        f"{type(layer).__name__}"
    )

    if hasattr(layer, "output_shape"):
        print(f"   Output shape: {layer.output_shape}")

print("\n" + "=" * 80)
print("NESTED MODEL DETAILS")
print("=" * 80)

for layer in model.layers:

    if isinstance(layer, tf.keras.Model):

        print("\n" + "-" * 80)
        print("Nested model:", layer.name)
        print("-" * 80)

        for i, sublayer in enumerate(layer.layers):

            if isinstance(
                sublayer,
                (
                    tf.keras.layers.Conv2D,
                    tf.keras.layers.DepthwiseConv2D
                )
            ):
                print(
                    f"{i}: "
                    f"{sublayer.name} | "
                    f"{type(sublayer).__name__}"
                )

                if hasattr(sublayer, "output_shape"):
                    print(
                        f"   Output: "
                        f"{sublayer.output_shape}"
                    )

print("\nInspection complete.")