# A class = a blueprint. Here: the blueprint of a bank account.
class BankAccount:

    # __init__ runs automatically when we create an account.
    # self = "this account". owner and balance are the info we give it.
    # balance=0 means: if no balance is given, start at 0.
    def __init__(self, owner, balance=0):
        self.owner = owner        # attribute: who owns the account
        self.balance = balance    # attribute: how much money
        self.history = []         # attribute: empty list to record operations

    # Method: add money
    def deposit(self, amount):
        if amount <= 0:                                   # check: amount must be positive
            raise ValueError("Deposit must be positive")  # stop with an error
        self.balance += amount                            # same as: balance = balance + amount
        self.history.append(f"deposit {amount}")          # record it in the list

    # Method: take money out
    def withdraw(self, amount):
        if amount > self.balance:                         # not enough money?
            raise ValueError("Not enough money")          # stop with an error
        self.balance -= amount                            # same as: balance = balance - amount
        self.history.append(f"withdraw {amount}")         # record it

    # __str__ decides what print(account) shows
    def __str__(self):
        return f"{self.owner} | Balance: {self.balance}"


# ---------- Test the class ----------
acc = BankAccount("Anis", 100)   # create an object: Anis's account with 100
acc.deposit(50)                  # balance becomes 150
acc.withdraw(30)                 # balance becomes 120
print(acc)                       # uses __str__ -> Anis | Balance: 120
print(acc.history)               # ['deposit 50', 'withdraw 30']

# try/except: try something risky, and catch the error instead of crashing
try:
    acc.withdraw(1000)
except ValueError as e:
    print("Error:", e)           # Error: Not enough money

    # (SavingsAccount inherits from BankAccount): it gets deposit, withdraw, history, __str__
class SavingsAccount(BankAccount):

    def __init__(self, owner, balance=0, rate=0.05):
        # super() = "the parent class". We reuse its __init__ instead of rewriting it
        super().__init__(owner, balance)
        self.rate = rate                      # new attribute: interest rate (5%)

    # New method that only savings accounts have
    def add_interest(self):
        interest = self.balance * self.rate   # 5% of the balance
        self.deposit(interest)                # reuse the parent's deposit method

    # Override: replace the parent's __str__ with our own version
    def __str__(self):
        return f"{self.owner} | Savings: {self.balance} | Rate: {self.rate*100}%"


# ---------- Test ----------
sav = SavingsAccount("Anis", 1000)
sav.add_interest()        # +5% = 50 -> 1050
print(sav)                # Anis | Savings: 1050.0 | Rate: 5.0%
print(sav.history)        # ['deposit 50.0']  <- recorded by the parent's method