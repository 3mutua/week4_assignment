from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import time

def simple_login_test():
    """Simple login test with automatic driver management"""
    
    try:
        # Auto-download and setup ChromeDriver
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service)

        # Test a public demo site
        driver.get("https://example.com")
        
        print("✅ Basic test successful! Selenium is working.")
        print(f"Page title: {driver.title}")
        
        # Take screenshot
        driver.save_screenshot("basic_test.png")
        print("📸 Screenshot saved!")
        
        driver.quit()
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    simple_login_test()