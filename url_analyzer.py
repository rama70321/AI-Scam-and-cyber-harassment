"""
URL and Phishing Heuristic Analyzer Module.
Evaluates domain patterns, protocols, IP-based URLs, shortening services,
excessive subdomains, suspicious keywords, and high-risk TLDs.
"""

import re
from urllib.parse import urlparse

# Known URL shortener domains
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd",
    "cutt.ly", "ow.ly", "buff.ly", "rb.gy", "shorturl.at", "tiny.cc"
}

# High-risk / abuse-heavy Top Level Domains
SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".cc", ".click", ".ru", ".club", ".work",
    ".link", ".info", ".site", ".vip", ".loan", ".date", ".men"
}

# Common phishing target brands / high-risk security keywords
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "secure", "banking", "update", "signin",
    "account", "bonus", "claim", "kyc", "sbi", "hdfc", "paypal",
    "netflix", "apple", "free-recharge", "reward", "gift",
    "password", "support", "refund", "wallet", "unfreeze", "dispute"
]


def analyze_url(raw_url: str) -> dict:
    """
    Analyzes a given URL for phishing and malicious heuristics.
    
    Returns:
        dict with risk_level, score, detected indicators, and recommendations.
    """
    if not raw_url or not isinstance(raw_url, str) or not raw_url.strip():
        return {
            "url": "",
            "risk_level": "UNKNOWN",
            "risk_score": 0,
            "indicators": ["Empty URL string provided."],
            "recommendation": "Please provide a valid web address.",
            "is_valid": False,
            "disclaimer": "Academic heuristic detection."
        }

    url = raw_url.strip()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url  # default schema for parsing

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    full_url = url.lower()

    indicators = []
    risk_score = 0  # 0 to 100 scale

    # 1. Check Protocol (HTTP vs HTTPS)
    if parsed.scheme == "http":
        indicators.append("Insecure HTTP protocol (Lacks SSL/TLS encryption).")
        risk_score += 20
    elif parsed.scheme == "https":
        # HTTPS is good, but phishing sites often use free LetsEncrypt certs too
        pass

    # 2. Check for Raw IP Address Hostname
    ip_pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
    if re.match(ip_pattern, hostname):
        indicators.append("IP Address used directly as hostname instead of a registered domain name.")
        risk_score += 40

    # 3. Check for URL Shorteners
    for shortener in SHORTENER_DOMAINS:
        if hostname == shortener or hostname.endswith("." + shortener):
            indicators.append(f"URL Shortener detected ({shortener}) hiding the true destination target.")
            risk_score += 25
            break

    # 4. Check for High-Risk TLDs
    for tld in SUSPICIOUS_TLDS:
        if hostname.endswith(tld):
            indicators.append(f"High-risk Top-Level Domain detected ({tld}).")
            risk_score += 25
            break

    # 5. Check for Excessive Subdomain Depth
    subdomains = hostname.split('.')
    if len(subdomains) > 3:
        indicators.append(f"Excessive subdomain depth ({len(subdomains)} levels) often used to spoof legitimate brand URLs.")
        risk_score += 20

    # 6. Check for Phishing / Security Keywords
    detected_kw = [kw for kw in SUSPICIOUS_KEYWORDS if kw in hostname or kw in path]
    if detected_kw:
        indicators.append(f"Suspicious security/phishing keywords found: {', '.join(detected_kw[:4])}.")
        risk_score += 25

    # 7. Check for @ symbol or double slashes in path (Credential Phishing / Redirect tricks)
    if "@" in url:
        indicators.append("Embedded '@' symbol detected (attempts to disguise the real host server).")
        risk_score += 35
    if "//" in path:
        indicators.append("Double forward slash '//' in URL path (potential open redirect vector).")
        risk_score += 15

    # 8. Excessive Hyphens in Domain
    if hostname.count('-') >= 2:
        indicators.append(f"Multiple hyphens ({hostname.count('-')}) in domain name (common in typo-squatting and phishing).")
        risk_score += 20

    # 9. URL Length Heuristic
    if len(url) > 75:
        indicators.append(f"Unusually long URL length ({len(url)} characters).")
        risk_score += 15

    # Final Risk Categorization
    risk_score = min(risk_score, 100)

    if risk_score >= 50:
        risk_level = "HIGH"
        recommendation = "CRITICAL: Do NOT visit this link or enter any personal credentials. High probability of phishing or credential harvesting."
    elif risk_score >= 25:
        risk_level = "MEDIUM"
        recommendation = "WARNING: Suspicious characteristics detected. Verify the sender and domain authenticity before interacting."
    else:
        risk_level = "LOW"
        recommendation = "Low heuristic risk indicators found. Always exercise standard digital caution."

    if not indicators:
        indicators.append("Standard domain structure and legitimate URL formatting.")

    return {
        "url": raw_url,
        "normalized_url": url,
        "hostname": hostname,
        "scheme": parsed.scheme.upper(),
        "risk_level": risk_level,
        "risk_score": risk_score,
        "indicators": indicators,
        "recommendation": recommendation,
        "is_valid": True,
        "disclaimer": "This analysis is heuristic-based and does not guarantee that a website is benign or malicious."
    }


if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "http://sbi-kyc-update-login.xyz/verify-account",
        "http://192.168.1.15/login.php",
        "https://bit.ly/claim-prize-now"
    ]
    for u in test_urls:
        res = analyze_url(u)
        print(f"URL: {u} -> Risk: {res['risk_level']} (Score: {res['risk_score']}%)")
