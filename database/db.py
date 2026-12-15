
transactions = {}
investigations = {}


def insert_transaction(data):
    transaction_id = data["id"]
    transactions[transaction_id] = data
    return transaction_id


def get_transaction(transaction_id):
    return transactions.get(transaction_id)


def update_transaction(transaction_id, data):
    if transaction_id not in transactions:
        return False

    transactions[transaction_id].update(data)
    return True


def save_investigation(result):
    transaction_id = result["transaction_id"]
    investigations[transaction_id] = result
    return True


def get_investigation(transaction_id):
    return investigations.get(transaction_id)
