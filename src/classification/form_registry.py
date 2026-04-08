# Registry of supported form types and their detection keywords
FORM_TYPES = {
    "SBI_ACCOUNT_OPENING": {
        "name": "SBI Account Opening Form",
        "keywords": ["ACCOUNT OPENING", "PERSONAL DETAILS", "APPLICANT", "NOMINATION"]
    },
    "SBI_PAY_IN_SLIP": {
        "name": "SBI Pay In Slip",
        "keywords": ["PAY IN SLIP", "DEPOSIT", "CASH/CHEQUE", "जमा पावती", "जमा पर्ची"]
    },
    "SBI_CHEQUE": {
        "name": "SBI Bank Cheque",
        "keywords": ["IFS CODE", "BEARER", "VALID FOR", "MONTHS", "PAY", "RUPEES"]
    }
}
