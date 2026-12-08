from pathlib import Path

from cleaner.schemas import BusinessRules


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DIRTY_DIRECTORY = PROJECT_ROOT / "datasets" / "dirty"

GROUND_TRUTH_DIRECTORY = (
    PROJECT_ROOT / "datasets" / "ground_truth"
)

BENCHMARK_CONFIGS = {
    "benchmark_ecommerce": {
        "filename": "benchmark_ecommerce.csv",

        "user_context": (
            "This is a synthetic e-commerce transaction dataset. "
            "Each order ID uniquely identifies an order. "
            "Status labels are case-insensitive. "
            "Negative amounts represent refunds. "
            "Refund reasons apply only to refunded transactions. "
            "Cancelled orders may have zero charges. "
            "High-value purchases are possible, but unusually "
            "large purchases require review without modification."
        ),

        "rules": BusinessRules(
            unique_identifiers=["order_id"],
            case_insensitive_columns=["status"],
            deterministic_relationships={},
        ),
    },

    "benchmark_inventory": {
        "filename": "benchmark_inventory.csv",

        "user_context": (
            "This is a synthetic inventory management dataset. "
            "Product IDs uniquely identify products. "
            "Category labels are case-insensitive. "
            "Each supplier code determines exactly one supplier "
            "region. Dates follow year-month-day ordering. "
            "Commas in unit prices represent thousands separators. "
            "Zero stock indicates an out-of-stock product. "
            "Paper clips are purchased and stocked in bulk. "
            "Product prices vary according to product type."
        ),

        "rules": BusinessRules(
            unique_identifiers=["product_id"],
            case_insensitive_columns=["category"],
            deterministic_relationships={
                "supplier_region": "supplier_code",
            },
        ),
    },

    "benchmark_employees": {
        "filename": "benchmark_employees.csv",

        "user_context": (
            "This is a synthetic employee records dataset. "
            "Employee IDs uniquely identify employee records. "
            "Department labels are case-insensitive. "
            "Active employees do not have termination dates. "
            "Senior management employees may receive substantially "
            "higher salaries than other employees. "
            "Dates follow year-month-day ordering."
        ),

        "rules": BusinessRules(
            unique_identifiers=["employee_id"],
            case_insensitive_columns=["department"],
            deterministic_relationships={},
        ),
    },
}