"""Dataset loading, validation, optional modern augmentation, and leakage-safe splitting.

Primary baseline dataset: UCI SMS Spam Collection (Dataset 228).
https://archive.ics.uci.edu/dataset/228/sms+spam+collection
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from backend.config import get_settings
from backend.ml_engine.preprocessing import preprocess_text

logger = logging.getLogger(__name__)

UCI_DATASET_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
]
UCI_RAW_FILENAME = "SMSSpamCollection"
UCI_ZIP_FILENAME = "smsspamcollection.zip"

# Curated modern smishing & legitimate transactional SMS samples.
# Strictly opt-in via `--augment` so pure UCI baseline metrics remain reproducible.
AUGMENTED_MODERN_SAMPLES: List[Tuple[str, str, str]] = [
    # Smishing / Delivery & Parcel
    ("spam", "USPS: Your package #US928471 could not be delivered due to an incomplete address. Update details within 12 hours at http://usps-redelivery-help.xyz/track", "smishing_delivery"),
    ("spam", "FedEx Alert: Shipment on hold pending $2.99 customs fee. Pay immediately to avoid return: https://bit.ly/3fdx-pay", "smishing_delivery"),
    ("spam", "DHL Express: Final notice! Confirm your home address before 6 PM or parcel #44821 will be returned to sender. http://dhl-confirm.top/info", "smishing_delivery"),
    ("spam", "India Post: Your parcel dispatch failed due to missing house number. Re-schedule here: hxxps://indiapost-parcel[.]click/update", "smishing_delivery"),
    ("spam", "Amazon Delivery: We attempted delivery twice. Claim your box and confirm slot at http://192.168.45.12:8080/rebook", "smishing_delivery"),
    ("spam", "Royal Mail: You have an unpaid shipping fee of GBP 1.99. Settle now at http://royalmail-fee-check.online/pay", "smishing_delivery"),
    ("spam", "Courier notice: Your order is waiting at the depot. Tap http://tinyurl.com/parcel-depot-99 to select a delivery window today.", "smishing_delivery"),
    ("spam", "E-ZPass Final Warning: Unpaid toll balance of $6.45. Avoid a $50 late penalty by paying today at https://ezpass-toll-billing.cyou/pay", "smishing_delivery"),
    ("spam", "FASTag Notice: Your toll wallet is suspended. Recharge Rs 300 urgently via http://fastag-kyc-update.site/renew", "smishing_delivery"),
    ("spam", "UPS: Package held at sorting hub. Verify zip code and card details for redelivery: http://ups-hub-release.shop", "smishing_delivery"),
    ("spam", "Evri: Sorry we missed you. Book a redelivery fee of £1.45 before midnight: http://evri-missed-parcel.vip/book", "smishing_delivery"),
    ("spam", "Your package has been detained at customs. Reply with full name and pay $4.20 clearance at http://customs-clear.rest/now", "smishing_delivery"),
    # Financial / Banking / KYC
    ("spam", "URGENT: Your Chase account has been temporarily locked due to suspicious login. Verify identity immediately: http://chase-secure-login.xyz", "financial_banking"),
    ("spam", "HDFC Bank Alert: Your netbanking KYC expires today! Update PAN card immediately to avoid account suspension: http://hdfc-kyc-verify.top", "financial_banking"),
    ("spam", "SBI Dear Customer, your YONO account will be blocked within 24 hrs. Update KYC now at http://sbi-yono-kyc.online/login", "financial_banking"),
    ("spam", "Wells Fargo Fraud Dept: Did you authorize a $1,240 wire transfer? Reply NO or secure your account at https://wf-alert-verify.link", "financial_banking"),
    ("spam", "PayPal Security: Unusual sign-in detected from Moscow. Confirm your password and card at http://paypal-restore.click/auth", "financial_banking"),
    ("spam", "B @ n k Alert: Your debit card is blocked. V-e-r-i-f-y account details urgently at http://card-unblock-secure.xyz", "financial_banking"),
    ("spam", "Bank of America: Your Zelle payment of $850 is pending review. Cancel or verify here: http://bofa-zelle-check.cfd/verify", "financial_banking"),
    ("spam", "ICICI Alert: Your credit card reward points worth Rs 9,850 expire tonight. Redeem cash at http://icici-points-redeem.live", "financial_banking"),
    ("spam", "Axis Bank: PAN verification pending. Failure to update KYC in 12 hours will freeze withdrawals: http://axis-update-pan.site", "financial_banking"),
    ("spam", "IRS Final Notice: You owe $2,380 in back taxes. Immediate payment required to avoid legal action. Call 1800-555-0194 or visit http://irs-tax-settle.xyz", "financial_banking"),
    ("spam", "HM Revenue: You are eligible for a GBP 412.80 tax refund. Submit bank details here: http://hmrc-refund-claim.icu", "financial_banking"),
    ("spam", "Your electricity connection will be disconnected tonight at 9:30 PM because previous bill was not updated. Call officer immediately at +91 9876543210.", "financial_banking"),
    # OTP / MFA Harvesting
    ("spam", "Security Alert: Someone requested a login to your bank. Share the 6-digit OTP sent to your phone with our agent to block the attack.", "otp_harvesting"),
    ("spam", "Microsoft Support: Unusual sign-in detected. Reply immediately with your 6-digit verification code to secure your account.", "otp_harvesting"),
    ("spam", "WhatsApp Team: Your account will be deleted. Send back the 6 digit registration code you just received to confirm ownership.", "otp_harvesting"),
    ("spam", "Apple ID: New sign-in from unknown device. Read back your 0TP code to our fraud desk at 1800-555-0142 to cancel.", "otp_harvesting"),
    ("spam", "Google Security: Reply YES and enter your MFA code 482910 at http://g-account-verify.xyz to stop unauthorized password reset.", "otp_harvesting"),
    ("spam", "Your UPI refund of Rs 4,500 is ready. Enter your UPI PIN and share the OTP code received on SMS to approve credit.", "otp_harvesting"),
    ("spam", "Chase Fraud Team calling shortly. Please keep your 6-digit one-time passcode ready and text it back to verify cancellation.", "otp_harvesting"),
    ("spam", "Telegram Security: Verify your login by sending the 5-digit code immediately or your number will be permanently banned.", "otp_harvesting"),
    ("spam", "Hi, I accidentally sent my bank verification code to your number by mistake. Please forward that 6 digit OTP right away!", "otp_harvesting"),
    ("spam", "K Y C Desk: Share your AADHAAR number, DOB and O T P to reactivate your blocked SIM card within 2 hours.", "otp_harvesting"),
    # Prize / Lottery / Job & Crypto Lures
    ("spam", "Congratulations! You have won a $1,000 Walmart gift card in our customer draw. Claim now at http://walmart-bonus-winner.buzz", "prize_lottery"),
    ("spam", "Work from home part-time! Earn $300-$500 daily liking YouTube videos. No experience needed. Message WhatsApp +44 7700900123", "prize_lottery"),
    ("spam", "Crypto Bonus: 0.45 BTC has been credited to your wallet. Verify account and deposit $50 gas fee at http://btc-claim-airdrop.xyz", "prize_lottery"),
    ("spam", "Exclusive Lottery Winner: Your mobile won Rs 25,00,000 in the annual Lucky Draw. Pay processing fee of Rs 2,500 to claim.", "prize_lottery"),
    ("spam", "Netflix Reward: Because you are a loyal member, claim 1 free year of Premium here: http://netflix-free-gift.shop/claim", "prize_lottery"),
    ("spam", "Amazon HR: We offer remote roles paying Rs 5,000 per day for 20 minutes work. Join now at http://bit.ly/amz-job-offer", "prize_lottery"),
    ("spam", "You have been selected for an instant personal loan of $25,000 at 0% APR with zero credit check. Apply: http://fast-loan-approval.top", "prize_lottery"),
    ("spam", "Claim your FREE iPhone 16 Pro! Only 2 units left. Pay $1.99 shipping today at http://iphone-lucky-prize.cyou", "prize_lottery"),
    # Impersonation & Social Engineering
    ("spam", "Hi Mom, I dropped my phone and broke the screen. This is my new number. Can you urgently transfer $450 to pay a bill? I'll pay you back tonight.", "impersonation"),
    ("spam", "Hey it's David the CEO, I'm stuck in a board meeting. Need you to buy 4 Apple gift cards ($200 each) discreetly and text me the codes ASAP.", "impersonation"),
    ("spam", "Police Dept Notice: A warrant has been linked to your SSN. Call immediately at +1-888-555-0177 to avoid arrest today.", "impersonation"),
    ("spam", "Social Security Admin: Your SSN has been suspended due to fraudulent activity. Press 1 or call +1-866-555-0182 right away.", "impersonation"),
    ("spam", "Hi Dad, lost my wallet and need help with taxi fare. Please send £120 to this temporary account immediately. Don't call, my mic is broken.", "impersonation"),
    ("spam", "HR Dept: Please review the updated payroll form and enter your work email password before 5 PM: http://hr-payroll-portal.sbs/login", "impersonation"),
    ("spam", "Geek Squad: Thank you for renewing your auto-protection plan for $399.99. To cancel this charge call +1-800-555-0166 immediately.", "impersonation"),
    ("spam", "Norton LifeLock: Your annual subscription of $449 has been charged. Dispute now by calling 1800-555-0155.", "impersonation"),
    ("spam", "Verizon Security: Your SIM card will be deactivated in 1 hour due to suspicious activity. Verify here: http://verizon-sim-check.lat", "impersonation"),
    ("spam", "T-Mobile: Free upgrade waiting for your account! Log in with your SSN and PIN at http://tmo-free-upgrade.click", "impersonation"),
    # Adversarial / Homoglyph / Obfuscated smishing
    ("spam", "Your \u0440\u0430yp\u0430l account is \u0455uspended. V\u0435rify now at http://xn--pypal-4ve.com/login", "financial_banking"),
    ("spam", "U\u200bR\u200bG\u200bE\u200bN\u200bT: Sh\u200bare your O-T-P c0de 481920 to stop unauthorized debit of $900.", "otp_harvesting"),
    ("spam", "D3livery f4iled! Upd4te addr3ss b3fore midnight at http://parcel-reattempt.vip", "smishing_delivery"),
    ("spam", "B a n k S e c u r i t y: Your card is frozen. C l i c k http://bank-alert-fix.xyz/unlock", "financial_banking"),
    # Legitimate modern transactional & conversational SMS (prevents false positives!)
    ("ham", "Your Google verification code is 482910. Do not share this code with anyone. Google will never ask you for it.", "legit_otp"),
    ("ham", "849201 is your GitHub two-factor authentication code. It expires in 10 minutes. Never share this code.", "legit_otp"),
    ("ham", "Your Chase Bank one-time passcode is 731409. We will never call or text you asking for this code.", "legit_otp"),
    ("ham", "Use code 552194 to sign in to your Microsoft account. If you did not request this, you can safely ignore this message.", "legit_otp"),
    ("ham", "Your Uber code is 3948. Never share this code. Reply STOP ALL to unsubscribe.", "legit_otp"),
    ("ham", "OTP for your transaction of Rs 1,250.00 at Swiggy is 609214. Valid for 5 mins. Do not disclose to anyone.", "legit_otp"),
    ("ham", "Your Amazon package has been delivered and left at the front porch. Track orders anytime in the Amazon app.", "legit_delivery"),
    ("ham", "UPS Update: Your shipment is out for delivery today between 2:00 PM and 5:00 PM.", "legit_delivery"),
    ("ham", "FedEx: Package delivered to reception desk at 11:42 AM. Signed by: M. Patel.", "legit_delivery"),
    ("ham", "Your grocery order from Instacart will arrive in 18 minutes. Reply to chat with your shopper.", "legit_delivery"),
    ("ham", "Alert: A debit of $42.50 was made on your card ending 4821 at Trader Joe's on Dec 12. No action needed if recognized.", "legit_bank"),
    ("ham", "Salary credited: INR 85,000.00 deposited into your account XX3912. Available balance updated in your banking app.", "legit_bank"),
    ("ham", "Reminder: Your dentist appointment is scheduled for Thursday at 10:30 AM. Reply C to confirm or call the clinic to reschedule.", "legit_personal"),
    ("ham", "Hey, are we still meeting for lunch around 12:30 today? I can grab a table near the window.", "legit_personal"),
    ("ham", "Mom, I just landed at the airport! Waiting for baggage now, will text you once I'm in the cab.", "legit_personal"),
    ("ham", "Flight AA412 to Chicago is now boarding at Gate B14. Safe travels!", "legit_travel"),
    ("ham", "Thanks for visiting our clinic today. Your prescription is ready for pickup at Pharmacy #4.", "legit_personal"),
    ("ham", "Hey team, I pushed the PR fixes for the login page. Let me know if you get a chance to review before standup.", "legit_work"),
    ("ham", "Your library books are due in 3 days. Renew them through the city library portal if you need more time.", "legit_personal"),
    ("ham", "Happy birthday! Hope you have an amazing day and let's catch up properly this weekend.", "legit_personal"),
    ("ham", "Dinner's ready whenever you get home. Left the porch light on for you.", "legit_personal"),
    ("ham", "Can you send me the PDF notes from yesterday's lecture when you have a minute? Thanks!", "legit_personal"),
    ("ham", "Your table reservation for 4 at Olive Bistro is confirmed for 7:30 PM tonight.", "legit_personal"),
    ("ham", "Reminder: Monthly electricity bill of $78.40 is set to autopay on the 25th. View details in your utility app.", "legit_bank"),
    ("ham", "Your monthly bank statement for November is now available inside the official mobile banking app.", "legit_bank"),
    ("ham", "Payment received! Thank you for paying $65.00 toward your internet bill via autopay.", "legit_bank"),
    ("ham", "Your ride is arriving in 3 minutes. Look for a silver Honda Civic near the main entrance.", "legit_personal"),
    ("ham", "Hi, I'm running about 10 minutes late because of traffic on the highway. See you soon!", "legit_personal"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_uci_dataset(raw_dir: Path, force: bool = False) -> Path:
    """Download and extract the UCI SMS Spam Collection into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_file = raw_dir / UCI_RAW_FILENAME
    if target_file.exists() and not force:
        logger.info("Using cached UCI dataset at %s", target_file)
        return target_file

    last_error: Exception | None = None
    for url in UCI_DATASET_URLS:
        try:
            logger.info("Downloading UCI SMS Spam Collection from %s", url)
            req = Request(url, headers={"User-Agent": "ScamShield-DatasetLoader/1.0"})
            with urlopen(req, timeout=30) as resp:  # nosec B310 - trusted static UCI URL
                content = resp.read()
            zip_path = raw_dir / UCI_ZIP_FILENAME
            zip_path.write_bytes(content)

            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                extracted = False
                for member in zf.namelist():
                    if member.endswith("SMSSpamCollection"):
                        target_file.write_bytes(zf.read(member))
                        extracted = True
                        break
                if not extracted:
                    raise ValueError("Archive did not contain SMSSpamCollection file.")
            logger.info("Extracted UCI dataset to %s (%d bytes)", target_file, target_file.stat().st_size)
            return target_file
        except Exception as exc:
            last_error = exc
            logger.warning("Download attempt failed for %s: %s", url, exc)

    raise RuntimeError(f"Failed to download UCI SMS Spam Collection: {last_error}")


def load_raw_uci(raw_file: Path) -> pd.DataFrame:
    """Load the tab-separated SMSSpamCollection file and validate schema."""
    if not raw_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {raw_file}")

    df = pd.read_csv(
        raw_file,
        sep="\t",
        header=None,
        names=["label", "message"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        on_bad_lines="warn",
    )
    df["source"] = "uci_sms_spam_collection"
    df["category"] = "baseline"
    return df


def validate_and_clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate required columns, drop nulls/empties, and inspect duplicates."""
    required = {"label", "message"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")

    total_raw = len(df)
    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str)

    invalid_labels = int((~df["label"].isin({"ham", "spam"})).sum())
    df = df[df["label"].isin({"ham", "spam"})]

    empty_messages = int((df["message"].str.strip() == "").sum())
    df = df[df["message"].str.strip() != ""]

    # Exact duplicate inspection
    exact_duplicates = int(df.duplicated(subset=["message"]).sum())

    # Normalized text for near-duplicate detection & leakage-safe grouping
    df["clean_text"] = df["message"].map(preprocess_text)
    df["norm_hash"] = df["clean_text"].map(lambda t: hashlib.md5(t.encode("utf-8")).hexdigest())
    near_duplicates = int(df.duplicated(subset=["norm_hash"]).sum())

    # Check label conflicts among identical normalized texts
    label_conflicts = int(
        (df.groupby("norm_hash")["label"].nunique() > 1).sum()
    )

    # Deduplicate exact duplicates (keep first) for cleaner evaluation
    df_dedup = df.drop_duplicates(subset=["message"], keep="first").reset_index(drop=True)
    df_dedup["target"] = (df_dedup["label"] == "spam").astype(int)

    class_counts = df_dedup["label"].value_counts().to_dict()
    stats: Dict[str, Any] = {
        "total_raw_rows": total_raw,
        "invalid_labels_dropped": invalid_labels,
        "empty_messages_dropped": empty_messages,
        "exact_duplicates_detected": exact_duplicates,
        "near_duplicates_detected": near_duplicates,
        "conflicting_label_groups": label_conflicts,
        "rows_after_deduplication": len(df_dedup),
        "class_distribution": class_counts,
        "spam_ratio": round(float(df_dedup["target"].mean()), 4) if len(df_dedup) else 0.0,
    }
    return df_dedup, stats


def build_augmented_dataframe() -> pd.DataFrame:
    """Return curated modern smishing/legit SMS samples."""
    rows = [
        {
            "label": label,
            "message": msg,
            "source": "augmented_modern_smishing",
            "category": cat,
        }
        for label, msg, cat in AUGMENTED_MODERN_SAMPLES
    ]
    return pd.DataFrame(rows)


def create_leakage_safe_splits(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train/val/test splits grouped by normalized text hash.

    Grouping by `norm_hash` ensures exact and near-duplicate messages never
    cross split boundaries (preventing optimistic leakage).
    """
    if "norm_hash" not in df.columns or "target" not in df.columns:
        raise ValueError("DataFrame must contain 'norm_hash' and 'target' columns.")

    # Use StratifiedGroupKFold (5 folds => ~20% test fold)
    n_test_folds = max(2, int(round(1.0 / test_size)))
    sgkf_test = StratifiedGroupKFold(n_splits=n_test_folds, shuffle=True, random_state=random_state)
    train_val_idx, test_idx = next(sgkf_test.split(df, df["target"], df["norm_hash"]))

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Split val (~10% of total => ~12.5% of train_val)
    rel_val = val_size / (1.0 - test_size)
    n_val_folds = max(2, int(round(1.0 / rel_val)))
    try:
        sgkf_val = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=random_state)
        train_idx, val_idx = next(sgkf_val.split(train_val_df, train_val_df["target"], train_val_df["norm_hash"]))
        train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
        val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
    except ValueError:
        # Fallback for tiny synthetic test datasets
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=rel_val,
            stratify=train_val_df["target"],
            random_state=random_state,
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)

    return train_df, val_df, test_df


def prepare_datasets(
    augment: bool = False,
    force_download: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """End-to-end dataset download, validation, split, and persistence."""
    settings = get_settings()
    raw_dir = settings.resolve_path(settings.data_raw_dir)
    processed_dir = settings.resolve_path(settings.data_processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_file = download_uci_dataset(raw_dir, force=force_download)
    uci_checksum = _sha256_file(raw_file)
    uci_df = load_raw_uci(raw_file)

    if augment:
        aug_df = build_augmented_dataframe()
        combined_df = pd.concat([uci_df, aug_df], ignore_index=True)
    else:
        combined_df = uci_df

    cleaned_df, inspection = validate_and_clean_dataframe(combined_df)
    train_df, val_df, test_df = create_leakage_safe_splits(
        cleaned_df, test_size=0.2, val_size=0.1, random_state=random_state
    )

    # Double-check zero hash overlap across splits
    train_hashes = set(train_df["norm_hash"])
    val_hashes = set(val_df["norm_hash"])
    test_hashes = set(test_df["norm_hash"])
    assert not (train_hashes & test_hashes), "Data leakage detected between train and test!"
    assert not (train_hashes & val_hashes), "Data leakage detected between train and val!"
    assert not (val_hashes & test_hashes), "Data leakage detected between val and test!"

    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    cleaned_df.to_csv(processed_dir / "full_cleaned.csv", index=False)

    summary = {
        "uci_raw_file": str(raw_file),
        "uci_sha256": uci_checksum,
        "augmented": augment,
        "augmented_count": int(len(AUGMENTED_MODERN_SAMPLES)) if augment else 0,
        "inspection": inspection,
        "splits": {
            "train": {"rows": len(train_df), "spam": int(train_df["target"].sum()), "ham": int((train_df["target"] == 0).sum())},
            "val": {"rows": len(val_df), "spam": int(val_df["target"].sum()), "ham": int((val_df["target"] == 0).sum())},
            "test": {"rows": len(test_df), "spam": int(test_df["target"].sum()), "ham": int((test_df["target"] == 0).sum())},
        },
        "source_breakdown": cleaned_df["source"].value_counts().to_dict(),
        "leakage_check_passed": True,
    }
    (processed_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "cleaned_df": cleaned_df,
        "summary": summary,
    }


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Download and prepare ScamShield SMS datasets.")
    parser.add_argument("--augment", action="store_true", help="Include curated modern smishing/OTP/delivery samples.")
    parser.add_argument("--force-download", action="store_true", help="Re-download UCI dataset even if cached.")
    args = parser.parse_args()

    result = prepare_datasets(augment=args.augment, force_download=args.force_download)
    print(json.dumps(result["summary"], indent=2))
