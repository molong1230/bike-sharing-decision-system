"""Train and persist the best regression model."""

from src.data_loader import load_hourly_data
from src.model import save_model_artifact, train_all_models


def main() -> None:
    df = load_hourly_data()
    _, comparison, artifact = train_all_models(df)
    model_path = save_model_artifact(artifact)

    print("模型訓練完成")
    print(f"最佳模型：{artifact['model_name']}")
    print(f"R2：{artifact['metrics']['r2']:.4f}")
    print(f"MAE：{artifact['metrics']['mae']:.2f}")
    print("\n模型比較：")
    print(comparison.to_string(index=False))
    print(f"\n已儲存至：{model_path}")


if __name__ == "__main__":
    main()
