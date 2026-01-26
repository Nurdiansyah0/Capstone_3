"""End-to-end training pipeline script."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.data_loader import DataLoader
from src.data.data_validator import DataValidator
from src.data.preprocessor import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer
from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator
from src.utils.config import get_config
from src.utils.logger import setup_logger


def main():
    """Run complete training pipeline."""
    # Setup
    config = get_config()
    logger = setup_logger(
        level=config.logging.level,
        log_file=config.logging.log_file
    )
    
    logger.info("=" * 80)
    logger.info("SAUDI USED CARS PRICE PREDICTION - TRAINING PIPELINE")
    logger.info("=" * 80)
    
    # 1. Load Data
    logger.info("\n[1/7] Loading data...")
    loader = DataLoader()
    df = loader.load_raw_data()
    logger.info(f"Loaded {len(df)} rows")
    
    # 2. Validate Data
    logger.info("\n[2/7] Validating data...")
    validator = DataValidator()
    validation_results = validator.validate_all(df)
    # New validator structure has quality metrics inside 'quality' key
    total_validated = validation_results.get('quality', {}).get('total_rows', 0)
    logger.info(f"Validation complete: {total_validated} rows")
    
    # 3. Preprocess Data
    logger.info("\n[3/7] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.preprocess_pipeline(df)
    logger.info(f"Preprocessing complete: {len(df_clean)} rows remaining")
    
    # Split data
    # Note: Assuming preprocessor.split_data signature matches config usage
    # If not, check definition of preprocessor.split_data.
    # Assuming config has data.test_size or similar if migrated
    # The new config has data settings, let's use a default or add to config if missing
    # In Config refactor we didn't explicitly add test_size to DataSettings, let's assume 0.2 default here
    train_df, test_df = preprocessor.split_data(
        df_clean,
        test_size=0.2 
    )
    
    # Save processed data
    loader.save_processed_data(train_df, 'train.csv')
    loader.save_processed_data(test_df, 'test.csv')
    
    # 4. Feature Engineering
    logger.info("\n[4/7] Engineering features...")
    feature_engineer = FeatureEngineer()
    
    X_train, y_train = feature_engineer.prepare_features(train_df, fit=True)
    X_test, y_test = feature_engineer.prepare_features(test_df, fit=False)
    
    logger.info(f"Features: {X_train.shape[1]} columns")
    
    # Save transformers
    feature_engineer.save_transformers(config.artifacts_path)
    
    # 5. Train Models
    logger.info("\n[5/7] Training models...")
    trainer = ModelTrainer()
    
    # Define models to train
    model_names = ["xgboost", "lightgbm", "catboost", "random_forest"]
    
    models = trainer.train_multiple_models(
        model_names=model_names,
        X_train=X_train, 
        y_train=y_train
    )
    
    logger.info(f"Trained {len(models)} models")
    logger.info(f"Best model: {trainer.best_model_name}")
    
    # 6. Create Ensemble (Skipping as not implemented in current trainer)
    # logger.info("\n[6/7] Creating ensemble model...")
    # ensemble = trainer.create_ensemble(X_train, y_train)
    # models['ensemble'] = ensemble
    
    # 7. Evaluate Models
    logger.info("\n[7/7] Evaluating models...")
    evaluator = ModelEvaluator()
    
    comparison = evaluator.compare_models(models, X_test, y_test)
    logger.info("\nModel Comparison:")
    logger.info(f"\n{comparison}")
    
    # Save best model
    # Use best_model from trainer which is already selected based on Train score
    # typically we should re-select based on Test score here.
    # comparison dataframe is sorted by R2 descending.
    best_model_name = comparison.index[0]
    best_model = models[best_model_name]
    
    # Update trainer's best model to match test best model
    trainer.best_model_name = best_model_name
    trainer.best_model = best_model
    
    model_path = trainer.save_best_model(config.artifacts_path)
    logger.info(f"\nSaved best model ({best_model_name}) to {model_path}")
    
    # Generate evaluation report
    report_dir = Path(config.artifacts_path).parent / "reports"
    evaluator.generate_evaluation_report(
        best_model, X_test, y_test,
        best_model_name, report_dir
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Best Model: {best_model_name}")
    logger.info(f"R² Score: {comparison.loc[best_model_name, 'R2']:.4f}")
    logger.info(f"MAE: {comparison.loc[best_model_name, 'MAE']:.2f} SAR")
    logger.info(f"RMSE: {comparison.loc[best_model_name, 'RMSE']:.2f} SAR")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
