
import os
import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException

APP_URL = os.environ["BOOLEAN_RETRIEVAL_URL"]

options = Options()
options.add_argument("--headless=new")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")

driver = webdriver.Chrome(options=options)

try:
    driver.get(APP_URL)

    wait = WebDriverWait(driver, 30)

    wake_button_xpath = (
        "//button[contains(., 'Yes, get this app back up')]"
    )

    try:
        # Wait for the wake-up button if the app is sleeping
        button = wait.until(
            EC.element_to_be_clickable(
                (By.XPATH, wake_button_xpath)
            )
        )

        print("App is asleep. Clicking wake-up button...")
        button.click()

        print("Waiting for app to boot...")
        time.sleep(30)

        print("App wake-up triggered successfully.")

    except TimeoutException:
        # No wake-up button appeared within 30 seconds
        print("App is already awake or wake-up button was not detected.")

finally:
    driver.quit()
