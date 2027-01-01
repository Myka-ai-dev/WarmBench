# Contributing to WarmBench

Thanks for your interest in contributing to WarmBench! This document provides guidelines and information for contributors.

## How to contribute

### Reporting bugs

If you find a bug, please open an issue on GitHub with:

- A clear description of the bug
- Steps to reproduce
- Expected behavior
- Actual behavior
- Your environment (OS, Python version, hardware)

### Suggesting enhancements

We welcome feature suggestions! Please open an issue with:

- A clear description of the feature
- Why it would be useful
- Any implementation ideas you have

### Submitting pull requests

1. Fork the repository
2. Create a new branch for your feature or bugfix
3. Make your changes
4. Write or update tests as needed
5. Ensure all tests pass
6. Update documentation if needed
7. Submit a pull request

## Development setup

### Prerequisites

- Python 3.8 or higher
- pip or conda for package management

### Installing development dependencies

```bash
git clone https://github.com/myka-ai-dev/WarmBench.git
cd WarmBench
pip install -e ".[dev]"
```

This installs WarmBench in editable mode along with development dependencies (pytest, black).

### Running tests

```bash
pytest tests/
```

### Code formatting

We use Black for code formatting:

```bash
black src/ tests/
```

## Code style

- Follow PEP 8 guidelines
- Use descriptive variable and function names
- Add docstrings to functions and classes
- Keep code simple and readable
- Write tests for new functionality

## Testing

- All new features should include tests
- Tests should cover edge cases and error conditions
- Aim for high test coverage
- Tests should be fast and independent

## Documentation

- Update README.md for user-facing changes
- Update CHANGELOG.md for all changes
- Add docstrings to new functions and classes
- Update examples if needed

## License

By contributing to WarmBench, you agree that your contributions will be licensed under the MIT License.

## Questions?

If you have questions about contributing, please open an issue or reach out to the maintainers.

Thank you for contributing to WarmBench!