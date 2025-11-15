def manual_sort_list_of_dicts(data, key):
    """
    Manually sort a list of dictionaries by a specific key
    Using bubble sort algorithm for demonstration
    """
    n = len(data)
    
    # Make sure all dictionaries have the key
    for item in data:
        if key not in item:
            raise KeyError(f"Key '{key}' not found in all dictionaries")
    
    # Bubble sort implementation
    for i in range(n):
        for j in range(0, n - i - 1):
            if data[j][key] > data[j + 1][key]:
                # Swap the elements
                data[j], data[j + 1] = data[j + 1], data[j]
    
    return data

# Test the function
sample_data = [
    {"name": "John", "age": 25},
    {"name": "Alice", "age": 30},
    {"name": "Bob", "age": 20}
]

sorted_data = manual_sort_list_of_dicts(sample_data.copy(), "age")
print("Manual sort result:", sorted_data)