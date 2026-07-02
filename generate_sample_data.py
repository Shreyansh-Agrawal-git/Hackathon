"""
generate_sample_data.py
========================

Deterministically generates a synthetic data/candidates.jsonl file in
NDJSON (one JSON object per line) format, matching the nested
"Redrob-style" candidate schema (profile / career_history / education
/ skills / certifications / languages / redrob_signals).

This lets the HireLens pipeline be exercised end-to-end before
plugging in a real 100k-record export. Defaults to 300 records;
pass a larger --count for heavier load testing.

Run:
    python generate_sample_data.py
    python generate_sample_data.py --count 5000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

random.seed(42)

TITLES = [
    "Backend Python Engineer", "Senior Backend Engineer", "Data Scientist",
    "Machine Learning Engineer", "Full Stack Developer", "DevOps Engineer",
    "Data Engineer", "Software Engineer", "Frontend Developer",
    "Site Reliability Engineer", "QA Automation Engineer",
    "Cloud Solutions Architect", "NLP Engineer", "Android Developer",
    "Platform Engineer", "Operations Manager", "Marketing Manager",
]

SKILL_POOL = [
    "Python", "Java", "SQL", "AWS", "Docker", "Kubernetes", "FastAPI",
    "Django", "Flask", "PostgreSQL", "MongoDB", "React", "JavaScript",
    "TypeScript", "Machine Learning", "Deep Learning", "PyTorch",
    "TensorFlow", "Pandas", "NumPy", "Spark", "Airflow", "Kafka",
    "CI/CD", "Jenkins", "Terraform", "Microservices", "REST API",
    "Git", "Linux", "NLP", "Computer Vision", "Scikit-learn", "Go",
    "Android", "Swift", "Kotlin", "GCP", "Azure", "Fine-tuning LLMs",
    "LoRA", "GANs", "TTS", "Feature Engineering", "Project Management",
]

PROFICIENCIES = ["beginner", "intermediate", "advanced"]

INSTITUTIONS = [
    "IIT Bombay", "IIT Delhi", "NIT Trichy", "BITS Pilani",
    "KIIT University", "Anna University", "VIT Vellore",
    "Delhi University", "Manipal Institute of Technology",
    "Pune University", "Lovely Professional University",
]

DEGREES = [
    "B.Tech", "M.Tech", "B.E.", "MCA", "B.Sc",
]

FIELDS_OF_STUDY = ["Computer Science", "Information Technology", "Mathematics", "Electronics"]

FIRST_NAMES = [
    "Aarav", "Vihaan", "Aditya", "Vivaan", "Arjun", "Sai", "Reyansh",
    "Krishna", "Ishaan", "Rohan", "Ananya", "Diya", "Priya", "Saanvi",
    "Aadhya", "Myra", "Kiara", "Anika", "Navya", "Riya", "Karthik",
    "Nikhil", "Pooja", "Sneha", "Rahul", "Amit", "Neha", "Sahil",
    "Tanya", "Varun", "Ira",
]

LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Iyer", "Nair", "Reddy", "Patel",
    "Singh", "Mehta", "Das", "Mukherjee", "Joshi", "Rao", "Kulkarni",
    "Chatterjee", "Vora", "Sethi",
]

LOCATIONS = [
    "Bengaluru, Karnataka", "Hyderabad, Telangana", "Pune, Maharashtra",
    "Mumbai, Maharashtra", "Delhi NCR", "Chennai, Tamil Nadu",
    "Bhubaneswar, Odisha", "Kolkata, West Bengal", "Ahmedabad, Gujarat",
    "Toronto", "Singapore",
]

COMPANIES = [
    "Mindtree", "Wipro", "Infosys", "TCS", "Acme Corp",
    "Dunder Mifflin", "Globex", "Initech", "Soylent Corp", "Umbrella Inc",
]

INDUSTRIES = ["IT Services", "Manufacturing", "Paper Products", "FinTech", "E-commerce"]
COMPANY_SIZES = ["1-50", "51-200", "201-500", "501-1000", "1001-5000", "10001+"]


def make_skill() -> dict:
    return {
        "name": random.choice(SKILL_POOL),
        "proficiency": random.choice(PROFICIENCIES),
        "endorsements": random.randint(0, 60),
        "duration_months": random.randint(1, 60),
    }


def make_career_entry(is_current: bool) -> dict:
    return {
        "company": random.choice(COMPANIES),
        "title": random.choice(TITLES),
        "start_date": "2021-01-01",
        "end_date": None if is_current else "2023-06-01",
        "duration_months": random.randint(6, 60),
        "is_current": is_current,
        "industry": random.choice(INDUSTRIES),
        "company_size": random.choice(COMPANY_SIZES),
        "description": "Worked on production systems, collaborated cross-functionally, "
        "and owned delivery of key features and improvements.",
    }


def make_candidate(idx: int) -> dict:
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    name = f"{first} {last}"
    title = random.choice(TITLES)
    experience_years = round(random.uniform(0.5, 14.0), 1)
    location = random.choice(LOCATIONS)
    current_company = random.choice(COMPANIES)
    current_industry = random.choice(INDUSTRIES)

    num_skills = random.randint(4, 10)
    skills = [make_skill() for _ in range(num_skills)]

    summary = (
        f"{title} with {experience_years} years of experience. "
        f"Comfortable across {', '.join(s['name'] for s in skills[:3])}."
    )

    num_history = random.randint(1, 3)
    career_history = [make_career_entry(i == 0) for i in range(num_history)]

    education = [
        {
            "institution": random.choice(INSTITUTIONS),
            "degree": random.choice(DEGREES),
            "field_of_study": random.choice(FIELDS_OF_STUDY),
            "start_year": 2014,
            "end_year": 2018,
            "grade": "8.0 CGPA",
            "tier": random.choice(["tier_1", "tier_2", "tier_3"]),
        }
    ]

    redrob_signals = {
        "profile_completeness_score": round(random.uniform(40, 98), 1),
        "signup_date": "2025-01-15",
        "last_active_date": "2026-05-01",
        "open_to_work_flag": random.choice([True, False]),
        "profile_views_received_30d": random.randint(0, 100),
        "applications_submitted_30d": random.randint(0, 10),
        "recruiter_response_rate": round(random.uniform(0.1, 0.6), 2),
        "avg_response_time_hours": round(random.uniform(10, 200), 1),
        "skill_assessment_scores": {},
        "connection_count": random.randint(20, 800),
        "endorsements_received": random.randint(0, 80),
        "notice_period_days": random.choice([0, 15, 30, 60, 90]),
        "expected_salary_range_inr_lpa": {
            "min": round(random.uniform(5, 20), 1),
            "max": round(random.uniform(20, 50), 1),
        },
        "preferred_work_mode": random.choice(["remote", "onsite", "hybrid", "flexible"]),
        "willing_to_relocate": random.choice([True, False]),
        "github_activity_score": round(random.uniform(-1, 10), 1),
        "search_appearance_30d": random.randint(0, 300),
        "saved_by_recruiters_30d": random.randint(0, 20),
        "interview_completion_rate": round(random.uniform(0.3, 0.9), 2),
        "offer_acceptance_rate": round(random.uniform(0.2, 0.8), 2),
        "verified_email": random.choice([True, False]),
        "verified_phone": random.choice([True, False]),
        "linkedin_connected": random.choice([True, False]),
    }

    return {
        "candidate_id": f"CAND_{idx:07d}",
        "profile": {
            "anonymized_name": name,
            "headline": f"{title} | {', '.join(s['name'] for s in skills[:2])}",
            "summary": summary,
            "location": location,
            "country": "India",
            "years_of_experience": experience_years,
            "current_title": title,
            "current_company": current_company,
            "current_company_size": random.choice(COMPANY_SIZES),
            "current_industry": current_industry,
        },
        "career_history": career_history,
        "education": education,
        "skills": skills,
        "certifications": [],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": redrob_signals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic HireLens candidate data.")
    parser.add_argument("--count", type=int, default=300, help="Number of records to generate.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/candidates.jsonl",
        help="Output path (NDJSON: one JSON object per line).",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as fh:
        for idx in range(1, args.count + 1):
            candidate = make_candidate(idx)
            fh.write(json.dumps(candidate))
            fh.write("\n")

    print(f"Wrote {args.count} synthetic NDJSON candidate record(s) to {output_path}")


if __name__ == "__main__":
    main()
