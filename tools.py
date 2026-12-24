from datetime import date

from langchain_core.tools import tool

# Made-up companies for testing
COMPANIES = {
    "shopkart": {"name": "ShopKart", "grievance_email": "grievance@shopkart.example.com"},
    "quickpay": {"name": "QuickPay", "grievance_email": "privacy@quickpay.example.com"},
    "fooddash": {"name": "FoodDash", "grievance_email": "dpo@fooddash.example.com"},
}

REQUEST_TYPES = {
    "access": "a summary of the personal data you hold about me and how it is processed",
    "correction": "correction of inaccurate personal data you hold about me",
    "erasure": "erasure of my personal data",
}

LOG = []


def lookup_company(name):
    return COMPANIES.get(name.strip().lower())


def company_for(name):
    """A listed company, or any other one with the email left for the user to fill in."""
    return lookup_company(name) or {"name": name.strip(),
                                    "grievance_email": "[add the company's grievance email]"}


def make_draft(company, request_type, user_name, details):
    ask = REQUEST_TYPES[request_type]
    extra = f"Details: {details}\n" if details else ""
    return (
        f"To: {company['grievance_email']}\n"
        f"Subject: Personal data {request_type} request\n\n"
        f"Dear {company['name']} team,\n\n"
        f"I, {user_name}, request {ask}.\n"
        f"{extra}\n"
        f"Please acknowledge this request.\n\n"
        f"Regards,\n{user_name}"
    )


def add_log(company_key, request_type):
    req_id = f"R{len(LOG) + 1:03d}"
    LOG.append({"id": req_id, "company": company_key, "type": request_type,
                "date": date.today().isoformat(), "status": "drafted"})
    return req_id


@tool
def find_company(name: str) -> str:
    """Find a company's grievance contact by its name."""
    company = lookup_company(name)
    if company is None:
        return f"Error: company '{name}' not found."
    return f"{company['name']}: grievance contact {company['grievance_email']}"


@tool
def draft_request(company_name: str, request_type: str, user_name: str, details: str) -> str:
    """Draft a data-rights request email. request_type must be access, correction or erasure."""
    company = lookup_company(company_name)
    if company is None:
        return f"Error: company '{company_name}' not found."
    if request_type not in REQUEST_TYPES:
        return f"Error: request_type must be one of {list(REQUEST_TYPES)}."
    if not details.strip():
        return ("Error: details is empty. Include how the company can identify the account, "
                "using what the user said, or ask the user.")
    req_id = add_log(company_name.strip().lower(), request_type)
    draft = make_draft(company, request_type, user_name, details)
    note = ("Note: DPDP data rights commence on 13 May 2027. "
            "Until then this request is not enforceable under DPDP.")
    return f"Request {req_id} drafted (not sent):\n\n{draft}\n\n{note}"