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
        level=config.get('logging.level', 'INFO'),
        log_file=config.get('logging.log_file')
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
    logger.info(f"Validation complete: {validation_results['quality']['total_rows']} rows")
    
    # 3. Preprocess Data
    logger.info("\n[3/7] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.preprocess_pipeline(df)
    logger.info(f"Preprocessing complete: {len(df_clean)} rows remaining")
    
    # Split data
    train_df, test_df = preprocessor.split_data(
        df_clean,
        test_size=config.get('preprocessing.test_size', 0.2)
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
    feature_engineer.save_transformers(config.model_artifacts_path)
    
    # 5. Train Models
    logger.info("\n[5/7] Training models...")
    trainer = ModelTrainer()
    
    models = trainer.train_all_models(
        X_train, y_train,
        X_test, y_test
    )
    
    logger.info(f"Trained {len(models)} models")
    logger.info(f"Best model: {trainer.best_model_name}")
    
    # 6. Create Ensemble
    logger.info("\n[6/7] Creating ensemble model...")
    ensemble = trainer.create_ensemble(X_train, y_train)
    models['ensemble'] = ensemble
    
    # 7. Evaluate Models
    logger.info("\n[7/7] Evaluating models...")
    evaluator = ModelEvaluator()
    
    comparison = evaluator.compare_models(models, X_test, y_test)
    logger.info("\nModel Comparison:")
    logger.info(f"\n{comparison}")
    
    # Save best model
    best_model_name = comparison.index[0]
    best_model = models[best_model_name]
    
    model_path = trainer.save_model(best_model, best_model_name)
    logger.info(f"\nSaved best model ({best_model_name}) to {model_path}")
    
    # Generate evaluation report
    report_dir = Path(config.model_artifacts_path).parent / "reports"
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
