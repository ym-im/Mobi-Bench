import os
import json
import re
import click
import shutil
from pathlib import Path
from typing import List, Tuple, Optional, Set

from verifier_utils import (
    parse_predicate_defs,
    parse_predicate_update_list,
    PredicateDefDict,
    normalize_predicate_def_json,
)


def check_json_decoding(json_path: str) -> bool:
    """Check if JSON file can be properly decoded."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            json.load(f)
        return True
    except json.JSONDecodeError:
        return False
    except Exception as e:
        print(f"File reading error: {json_path}, Error: {str(e)}")
        return False


def check_sequential_actions(actions_files: List[str]) -> List[str]:
    """Check if actions.json files start from 0 and are sequential."""
    errors = []

    # Extract number part from filenames
    pattern = re.compile(r"(\d+)_actions\.json$")
    numbers = []

    for file_path in actions_files:
        match = pattern.search(os.path.basename(file_path))
        if match:
            numbers.append(int(match.group(1)))

    # Check if numbers start from 0
    if not numbers:
        return errors

    if min(numbers) != 0:
        errors.append(
            f"actions.json files don't start from 0. Minimum number: {min(numbers)}"
        )

    # Check if numbers are sequential
    numbers.sort()
    expected_numbers = set(range(min(numbers), max(numbers) + 1))
    missing_numbers = expected_numbers - set(numbers)

    if missing_numbers:
        for num in missing_numbers:
            errors.append(f"Missing actions.json file number {num}")

    return errors


def check_file_sets(base_dir: str) -> List[str]:
    """Check if all four required files exist for each number."""
    errors = []

    # Get all files
    all_files = [
        f for f in os.listdir(base_dir) if os.path.isfile(os.path.join(base_dir, f))
    ]

    # Extract number part from filenames
    actions_pattern = re.compile(r"(\d+)_actions\.json$")
    parsed_pattern = re.compile(r"(\d+)_parsed\.xml$")
    png_pattern = re.compile(r"(\d+)\.png$")
    xml_pattern = re.compile(r"(\d+)\.xml$")

    # Extract numbers for each pattern
    actions_nums = set()
    parsed_nums = set()
    png_nums = set()
    xml_nums = set()

    for f in all_files:
        actions_match = actions_pattern.search(f)
        if actions_match:
            actions_nums.add(int(actions_match.group(1)))

        parsed_match = parsed_pattern.search(f)
        if parsed_match:
            parsed_nums.add(int(parsed_match.group(1)))

        png_match = png_pattern.search(f)
        if png_match:
            png_nums.add(int(png_match.group(1)))

        xml_match = xml_pattern.search(f)
        if xml_match:
            xml_nums.add(int(xml_match.group(1)))

    # All number sets
    all_nums = actions_nums | parsed_nums | png_nums | xml_nums

    # Check if all four files exist for each number
    for num in all_nums:
        missing_files = []

        if num not in actions_nums:
            missing_files.append(f"{num}_actions.json")
        if num not in parsed_nums:
            missing_files.append(f"{num}_parsed.xml")
        if num not in png_nums:
            missing_files.append(f"{num}.png")
        if num not in xml_nums:
            missing_files.append(f"{num}.xml")

        if missing_files:
            errors.append(
                f"Number {num} is missing the following files: {', '.join(missing_files)}"
            )

    return errors


def check_predicates_json(app_dir: Path) -> Tuple[bool, int]:
    """Check if predicates.json exists and return its length."""
    predicates_path = app_dir / "predicates.json"

    if not predicates_path.exists():
        return False, 0

    try:
        with open(predicates_path, "r", encoding="utf-8") as f:
            predicates_data = json.load(f)
            return True, len(predicates_data)
    except Exception:
        return True, 0  # File exists but couldn't get length


def check_actions_json_schema(actions_file: Path) -> List[str]:
    """Check if actions.json file follows the correct schema."""
    errors = []

    def check_predicate_list(
        predicate_list, field_name: str, action_index: int
    ) -> None:
        if not isinstance(predicate_list, list):
            errors.append(
                f"{field_name} at index {action_index} in {actions_file.name} should be a list"
            )
        else:
            for j, pred in enumerate(predicate_list):
                if not isinstance(pred, dict):
                    errors.append(
                        f"Predicate at index {j} in {field_name} at index {action_index} in {actions_file.name} should be an object"
                    )
                elif "Predicate" not in pred:
                    errors.append(
                        f"Predicate at index {j} in {field_name} at index {action_index} in {actions_file.name} is missing required field 'Predicate'"
                    )

                # Updated_Predicates와 Changed_Predicate_by_action에서만 값 타입 검사
                if field_name in ["Updated_Predicates", "Changed_Predicate_by_action"]:
                    for values in pred.values():
                        if not isinstance(values, (str, int, float, bool)):
                            errors.append(
                                f"Predicate at index {j} in {field_name} at index {action_index} in {actions_file.name} has non-string, non-int, non-float, non-bool value: {values}"
                            )

    try:
        with open(actions_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            errors.append(f"{actions_file.name} should be a list")
            return errors

        for i, action in enumerate(data):
            if "Updated_Predciates_on_Screen" in action:
                check_predicate_list(
                    action["Updated_Predciates_on_Screen"],
                    "Updated_Predciates_on_Screen",
                    i,
                )

            if "Changed_Predicate_by_action" in action:
                check_predicate_list(
                    action["Changed_Predicate_by_action"],
                    "Changed_Predicate_by_action",
                    i,
                )

            if "Updated_Predicates" in action:
                errors.append(
                    f"Invalid Key: Updated_Predicates at index {i} in {actions_file.name}"
                )

    except Exception as e:
        errors.append(f"Error processing {actions_file.name}: {str(e)}")

    return errors


def check_actions_are_defined_in_predicates(
    action_file: Path, predicates: PredicateDefDict
) -> List[str]:
    errors: List[str] = []
    with open(action_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    last_data = data[-1]
    updates = []
    if "Changed_Predicate_by_action" in last_data:
        updates.extend(last_data["Changed_Predicate_by_action"])

    if "Updated_Predciates_on_Screen" in last_data:
        updates.extend(last_data["Updated_Predciates_on_Screen"])

    for update in updates:
        try:
            _ = parse_predicate_update_list([update], predicates)
        except ValueError as e:
            errors.append(f"Error parsing predicate updates: {str(e)}")

    return errors


@click.command()
@click.argument("base_path", default="dataset/mobilegpt")
@click.option("--app", "-a", help="App name to check (regex pattern)")
@click.option(
    "--remove", "-r", is_flag=True, help="Remove all subdirectories with errors"
)
def main(base_path: str, app: Optional[str] = None, remove: bool = False):
    """
    Script to check if data in dataset/mobilegpt path is correct.

    BASE_PATH: Base path to check (default: dataset/mobilegpt)
    """
    base_dir = Path(base_path)

    if not base_dir.exists():
        print(f"Error: Path {base_path} does not exist.")
        return

    # Get app directory list
    app_dirs = [d for d in base_dir.iterdir() if d.is_dir()]

    # Filter apps (apply regex pattern)
    if app:
        app_pattern = re.compile(app)
        app_dirs = [d for d in app_dirs if app_pattern.search(d.name)]

        if not app_dirs:
            print(f"Warning: No apps match the pattern '{app}'.")
            return

    has_errors = False
    # Track list of subdirectories with errors
    error_subdirs: Set[Path] = set()

    print("Checking predicates.json files:")
    for app_dir in app_dirs:
        has_predicates, predicates_length = check_predicates_json(app_dir)
        if has_predicates:
            print(
                f"  - {app_dir.name}: predicates.json found, Number of predicates: {predicates_length}"
            )

        else:
            print(f"  - {app_dir.name}: predicates.json NOT FOUND")
            has_errors = True
            error_subdirs.add(app_dir)

    print("\nChecking for other issues:")

    for app_dir in app_dirs:
        has_predicates, _ = check_predicates_json(app_dir)
        if has_predicates:
            with open(
                os.path.join(app_dir, "predicates.json"), "r", encoding="utf-8"
            ) as f:
                predicates_data = json.load(f)
                predicates = parse_predicate_defs(
                    normalize_predicate_def_json(predicates_data)
                )
        else:
            predicates = None

        app_has_errors = False

        # 1. Check JSON decoding
        json_files = list(app_dir.glob("**/*.json"))
        invalid_jsons = []

        for json_file in json_files:
            if not check_json_decoding(str(json_file)):
                invalid_jsons.append(str(json_file.relative_to(base_dir)))

        if invalid_jsons:
            if not app_has_errors:
                print(f"\n===== App: {app_dir.name} =====")
                app_has_errors = True

            print("\n[1] JSON files with decoding errors:")
            for file_path in invalid_jsons:
                print(f"  - {file_path}")

            has_errors = True
            error_subdirs.add(app_dir)

        # 2. Check actions.json file order
        actions_files = list(app_dir.glob("**/*_actions.json"))

        # Check each directory separately
        subdirs = {f.parent for f in actions_files}
        for subdir in subdirs:
            subdir_actions = [f for f in actions_files if f.parent == subdir]
            subdir_actions_str = [str(f) for f in subdir_actions]
            seq_errors = check_sequential_actions(subdir_actions_str)

            if seq_errors:
                if not app_has_errors:
                    print(f"\n===== App: {app_dir.name} =====")
                    app_has_errors = True

                print(f"\n[2] Sequential actions errors in {subdir}:")
                for error in seq_errors:
                    print(f"  - {error}")

                has_errors = True
                error_subdirs.add(subdir)

            # 2.1 Check actions.json schema
            schema_errors = {}
            for actions_file in subdir_actions:
                file_errors = check_actions_json_schema(actions_file)
                if predicates is not None and not file_errors:
                    file_errors += check_actions_are_defined_in_predicates(
                        actions_file, predicates
                    )
                if file_errors:
                    schema_errors[actions_file.name] = file_errors

            if schema_errors:
                if not app_has_errors:
                    print(f"\n===== App: {app_dir.name} =====")
                    app_has_errors = True

                print(f"\n[2.1] actions.json schema errors in {subdir}:")
                for file_name, errors in schema_errors.items():
                    print(f"  - {file_name}:")
                    for error in errors:
                        print(f"    - {error}")

                has_errors = True
                error_subdirs.add(subdir)

        # 3. Check if all four files exist for each number
        for subdir in subdirs:
            file_set_errors = check_file_sets(str(subdir))

            if file_set_errors:
                if not app_has_errors:
                    print(f"\n===== App: {app_dir.name} =====")
                    app_has_errors = True

                print(f"\n[3] File set errors in {subdir}:")
                for error in file_set_errors:
                    print(f"  - {error}")

                has_errors = True
                error_subdirs.add(subdir)

    if not has_errors:
        print("No issues found.")
    elif remove and error_subdirs:
        print("\n\nList of directories with errors:")
        for i, subdir in enumerate(error_subdirs, 1):
            print(f"{i}. {subdir}")

        confirm = (
            input("\nDo you want to remove these directories? (y/n): ").strip().lower()
        )
        if confirm == "y":
            for subdir in error_subdirs:
                try:
                    if subdir.exists():
                        shutil.rmtree(subdir)
                        print(f"Removed: {subdir}")
                except Exception as e:
                    print(f"Failed to remove: {subdir}, Error: {str(e)}")
            print("All directories with errors have been removed.")
        else:
            print("Removal cancelled.")


if __name__ == "__main__":
    main()
