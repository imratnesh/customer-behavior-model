import os
import logging
import signal
import sys
from datetime import datetime
from typing import Dict, Optional
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.events import EVENT_JOB_EXECUTED, EVENT_JOB_ERROR
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.executors.pool import ThreadPoolExecutor, ProcessPoolExecutor

from src.training_pipeline import main as run_training_pipeline
from src.online_update import OnlineUpdater
from src.config import MODEL_DIR, TRAINING_CONFIG


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PipelineScheduler:
    def __init__(
        self,
        jobstore_url: str = "sqlite:///pipeline/jobs.db",
        timezone: str = "UTC",
        max_instances: int = 1
    ):
        """Initialize the pipeline scheduler.
        
        Args:
            jobstore_url: SQLite database URL for job storage
            timezone: Timezone for scheduling
            max_instances: Maximum number of concurrent job instances
        """
        self.timezone = pytz.timezone(timezone)
        self.max_instances = max_instances
        
        # Configure job stores and executors
        jobstores = {
            'default': SQLAlchemyJobStore(url=jobstore_url)
        }
        
        executors = {
            'default': ThreadPoolExecutor(20),
            'processpool': ProcessPoolExecutor(5)
        }
        
        job_defaults = {
            'coalesce': False,
            'max_instances': self.max_instances,
            'misfire_grace_time': 3600  # 1 hour
        }
        
        # Initialize scheduler
        self.scheduler = BackgroundScheduler(
            jobstores=jobstores,
            executors=executors,
            job_defaults=job_defaults,
            timezone=self.timezone
        )
        
        # Initialize online updater
        self.online_updater = OnlineUpdater()
        
        # Set up event listeners
        self.scheduler.add_listener(
            self._job_listener,
            EVENT_JOB_EXECUTED | EVENT_JOB_ERROR
        )
        
        # Register signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _job_listener(self, event):
        """Handle job execution events."""
        if event.exception:
            logger.error(
                f"Job {event.job_id} failed with error: {str(event.exception)}"
            )
        else:
            logger.info(f"Job {event.job_id} completed successfully")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info("Received shutdown signal. Shutting down scheduler...")
        self.shutdown()
        sys.exit(0)
    
    def schedule_training_pipeline(
        self,
        cron_expression: str = "0 0 * * 0",  # Weekly at midnight on Sunday
        job_id: str = "training_pipeline"
    ) -> None:
        """Schedule the training pipeline job.
        
        Args:
            cron_expression: Cron expression for scheduling
            job_id: Unique identifier for the job
        """
        self.scheduler.add_job(
            run_training_pipeline,
            CronTrigger.from_crontab(cron_expression),
            id=job_id,
            replace_existing=True,
            executor='processpool'  # Use process pool for CPU-intensive training
        )
        logger.info(f"Scheduled training pipeline with cron: {cron_expression}")
    
    def schedule_online_updates(
        self,
        interval_minutes: int = 60,
        job_id: str = "online_updates"
    ) -> None:
        """Schedule the online updates job.
        
        Args:
            interval_minutes: Update interval in minutes
            job_id: Unique identifier for the job
        """
        self.scheduler.add_job(
            self.online_updater.update_model,
            'interval',
            minutes=interval_minutes,
            id=job_id,
            replace_existing=True
        )
        logger.info(f"Scheduled online updates every {interval_minutes} minutes")
    
    def schedule_model_evaluation(
        self,
        cron_expression: str = "0 0 * * *",  # Daily at midnight
        job_id: str = "model_evaluation"
    ) -> None:
        """Schedule periodic model evaluation.
        
        Args:
            cron_expression: Cron expression for scheduling
            job_id: Unique identifier for the job
        """
        def evaluate_model():
            try:
                # Load latest model
                model_path = os.path.join(MODEL_DIR, "model.keras")
                if not os.path.exists(model_path):
                    logger.warning("No model found for evaluation")
                    return
                
                # Run evaluation
                from src.model import load_model
                model = load_model(model_path)
                
                # Get test data
                from src.data_loader import load_data
                from src.feature_engineering import extract_features_and_label
                
                data_generator = load_data()
                X_test = []
                y_test = []
                
                for user_info, transactions in data_generator:
                    features, label = extract_features_and_label(
                        user_info, transactions, datetime.now()
                    )
                    X_test.append(features)
                    y_test.append(label)
                
                X_test = np.array(X_test)
                y_test = np.array(y_test)
                
                # Evaluate
                from sklearn.metrics import classification_report
                y_pred = model.predict(X_test)
                y_pred_classes = np.argmax(y_pred, axis=1)
                
                report = classification_report(
                    y_test, y_pred_classes,
                    target_names=["Churned", "Idle", "Active"]
                )
                
                # Log results
                logger.info("\nModel Evaluation Report:\n" + report)
                
                # Save report
                report_path = os.path.join(
                    MODEL_DIR,
                    f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                )
                with open(report_path, 'w') as f:
                    f.write(report)
                
            except Exception as e:
                logger.error(f"Error in model evaluation: {str(e)}")
        
        self.scheduler.add_job(
            evaluate_model,
            CronTrigger.from_crontab(cron_expression),
            id=job_id,
            replace_existing=True
        )
        logger.info(f"Scheduled model evaluation with cron: {cron_expression}")
    
    def start(self) -> None:
        """Start the scheduler."""
        try:
            self.scheduler.start()
            logger.info("Pipeline scheduler started")
        except Exception as e:
            logger.error(f"Error starting scheduler: {str(e)}")
            raise
    
    def shutdown(self) -> None:
        """Shutdown the scheduler gracefully."""
        try:
            self.scheduler.shutdown()
            logger.info("Pipeline scheduler shut down")
        except Exception as e:
            logger.error(f"Error shutting down scheduler: {str(e)}")
            raise


def main():
    """Main function to run the scheduler."""
    try:
        # Create scheduler instance
        scheduler = PipelineScheduler()
        
        # Schedule jobs
        scheduler.schedule_training_pipeline()  # Weekly training
        scheduler.schedule_online_updates(interval_minutes=60)  # Hourly updates
        scheduler.schedule_model_evaluation()  # Daily evaluation
        
        # Start scheduler
        scheduler.start()
        
        # Keep the main thread alive
        while True:
            signal.pause()
            
    except KeyboardInterrupt:
        logger.info("Received keyboard interrupt. Shutting down...")
        scheduler.shutdown()
    except Exception as e:
        logger.error(f"Error in scheduler: {str(e)}")
        raise


if __name__ == "__main__":
    main()
    scheduler = PipelineScheduler()

    # Custom training schedule (e.g., every Monday at 2 AM)
    scheduler.schedule_training_pipeline(cron_expression="0 2 * * 1")

    # Custom online update interval (e.g., every 30 minutes)
    scheduler.schedule_online_updates(interval_minutes=30)

    # Custom evaluation schedule (e.g., every 6 hours)
    scheduler.schedule_model_evaluation(cron_expression="0 */6 * * *")



