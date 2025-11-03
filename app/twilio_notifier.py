# twilio_notifier.py
import os
import logging
from twilio.rest import Client
from twilio.base.exceptions import TwilioRestException
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TwilioNotifier:
    """Handles sending SMS notifications via Twilio."""

    def __init__(self):
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        self.from_number = os.getenv("TWILIO_FROM_NUMBER")
        self.sales_rep_number = os.getenv("SALES_REP_PHONE_NUMBER")

        if not all([self.account_sid, self.auth_token, self.from_number, self.sales_rep_number]):
            logging.error("Missing required Twilio environment variables.")
            # raise ValueError("Missing required Twilio environment variables.")
            self.client = None
        else:
            try:
                self.client = Client(self.account_sid, self.auth_token)
                logging.info("Twilio client initialized successfully.")
            except Exception as e:
                logging.error(f"Failed to initialize Twilio client: {e}")
                self.client = None

    def send_sales_lead_sms(self, customer_name: str, customer_phone: str, product_query: str):
        """Sends an SMS to the sales rep with lead details."""
        if not self.client:
            logging.error("Twilio client not initialized. Cannot send SMS.")
            return False

        message_body = (
            f"New Sales Lead:\n"
            f"Name: {customer_name}\n"
            f"Phone: {customer_phone}\n"
            f"Inquired about: {product_query}"
        )

        try:
            message = self.client.messages.create(
                body=message_body,
                from_=self.from_number,
                to=self.sales_rep_number
            )
            logging.info(f"SMS sent successfully to sales rep. SID: {message.sid}")
            return True
        except TwilioRestException as e:
            logging.error(f"Failed to send Twilio SMS: {e}")
            return False
        except Exception as e:
            logging.error(f"An unexpected error occurred sending Twilio SMS: {e}")
            return False

# Optional: Initialize a single instance for use in FastAPI
# This avoids re-initializing the client on every request.
twilio_notifier_instance = TwilioNotifier()