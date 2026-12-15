document.addEventListener("DOMContentLoaded", () => {
  const rows = Array.from(document.querySelectorAll("#inventoryRows tr"));
  const search = document.getElementById("globalSearch");
  const cartElement = document.getElementById("cartItems");
  const cart = new Map();
  const products = {
    sweater: { id: "sweater", name: "Cloud Knit Sweater", price: 58, icon: "✦", thumb: "thumb-sweater" },
    tote: { id: "tote", name: "Everyday Tote", price: 24, icon: "▱", thumb: "thumb-tote" },
    candle: { id: "candle", name: "Amber Glass Candle", price: 28, icon: "♨", thumb: "thumb-candle" },
    mug: { id: "mug", name: "Weekend Ceramic Mug", price: 18, icon: "☕", thumb: "thumb-mug" }
  };
  let stockFilter = "all";
  let paymentMethod = "card";

  const money = (value) => `$${value.toFixed(2)}`;

  function filterInventory() {
    const query = search.value.trim().toLowerCase();
    let visibleCount = 0;
    rows.forEach((row) => {
      const matchesName = row.dataset.name.toLowerCase().includes(query);
      const matchesStock = stockFilter === "all" || row.dataset.stock === stockFilter;
      row.hidden = !(matchesName && matchesStock);
      if (!row.hidden) visibleCount += 1;
    });
    document.getElementById("inventoryEmpty").hidden = visibleCount > 0;
  }

  document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => {
      stockFilter = button.dataset.filter;
      document.querySelectorAll(".tab-button").forEach((tab) => tab.classList.toggle("active", tab === button));
      filterInventory();
    });
  });
  search.addEventListener("input", filterInventory);

  function updateCart() {
    const items = Array.from(cart.values());
    const itemCount = items.reduce((sum, item) => sum + item.quantity, 0);
    const subtotal = items.reduce((sum, item) => sum + item.price * item.quantity, 0);
    const tax = subtotal * 0.08;
    const total = subtotal + tax;

    document.getElementById("cartCount").textContent = `${itemCount} ${itemCount === 1 ? "item" : "items"}`;
    document.getElementById("subtotalValue").textContent = money(subtotal);
    document.getElementById("taxValue").textContent = money(tax);
    document.getElementById("totalValue").textContent = money(total);
    document.getElementById("chargeAmount").textContent = money(total);
    document.getElementById("checkoutButton").disabled = itemCount === 0;

    if (items.length === 0) {
      cartElement.innerHTML = '<div class="cart-empty">Your cart is waiting<br><small>Tap a product above to get started</small></div>';
      return;
    }

    cartElement.innerHTML = items.map((item) => `
      <div class="cart-line" data-cart-id="${item.id}">
        <div class="cart-product-info">
          <i class="product-thumb ${item.thumb}">${item.icon}</i>
          <span class="cart-product-copy"><strong>${item.name}</strong><small>${money(item.price)} each</small></span>
        </div>
        <div class="cart-line-actions">
          <div class="quantity-control" aria-label="Quantity for ${item.name}">
            <button type="button" data-action="decrease" aria-label="Decrease ${item.name} quantity">−</button>
            <span>${item.quantity}</span>
            <button type="button" data-action="increase" aria-label="Increase ${item.name} quantity">+</button>
          </div>
          <button type="button" class="remove-item" data-action="remove" aria-label="Remove ${item.name}">×</button>
        </div>
      </div>`).join("");
  }

  document.getElementById("quickProducts").addEventListener("click", (event) => {
    const button = event.target.closest("[data-product]");
    if (!button) return;
    const product = products[button.dataset.product];
    if (!product) return;
    const existing = cart.get(product.id);
    cart.set(product.id, { ...product, quantity: existing ? existing.quantity + 1 : 1 });
    document.getElementById("checkoutMessage").textContent = "";
    updateCart();
  });

  cartElement.addEventListener("click", (event) => {
    const button = event.target.closest("[data-action]");
    if (!button) return;
    const line = button.closest("[data-cart-id]");
    const item = cart.get(line.dataset.cartId);
    if (!item) return;

    if (button.dataset.action === "remove" || (button.dataset.action === "decrease" && item.quantity === 1)) {
      cart.delete(item.id);
    } else if (button.dataset.action === "decrease") {
      item.quantity -= 1;
    } else if (button.dataset.action === "increase") {
      item.quantity += 1;
    }
    document.getElementById("checkoutMessage").textContent = "";
    updateCart();
  });

  document.querySelectorAll(".payment-option").forEach((button) => {
    button.addEventListener("click", () => {
      paymentMethod = button.dataset.payment;
      document.querySelectorAll(".payment-option").forEach((option) => option.classList.toggle("active", option === button));
    });
  });

  document.getElementById("checkoutButton").addEventListener("click", () => {
    if (cart.size === 0) return;
    const subtotal = Array.from(cart.values()).reduce((sum, item) => sum + item.price * item.quantity, 0);
    const methodName = { card: "Card", cash: "Cash", other: "Other" }[paymentMethod];
    document.getElementById("checkoutMessage").textContent = `${methodName} payment of ${money(subtotal * 1.08)} completed.`;
    cart.clear();
    updateCart();
  });

  const sidebar = document.getElementById("sidebar");
  const scrim = document.getElementById("sidebarScrim");
  function closeSidebar() {
    sidebar.classList.remove("open");
    scrim.classList.remove("visible");
  }
  document.getElementById("menuToggle").addEventListener("click", () => {
    const isOpen = sidebar.classList.toggle("open");
    scrim.classList.toggle("visible", isOpen);
  });
  scrim.addEventListener("click", closeSidebar);
  document.querySelectorAll(".nav-link").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".nav-link").forEach((link) => link.classList.toggle("active", link === button));
      document.getElementById(button.dataset.target).scrollIntoView({ behavior: "smooth", block: "start" });
      closeSidebar();
    });
  });

  const notificationButton = document.getElementById("notificationButton");
  const notificationPopover = document.getElementById("notificationPopover");
  notificationButton.addEventListener("click", () => {
    notificationPopover.hidden = !notificationPopover.hidden;
    notificationButton.setAttribute("aria-expanded", String(!notificationPopover.hidden));
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".notification-wrap")) {
      notificationPopover.hidden = true;
      notificationButton.setAttribute("aria-expanded", "false");
    }
  });

  document.querySelectorAll(".alert-dismiss").forEach((button) => {
    button.addEventListener("click", () => {
      button.closest(".alert-item").remove();
      document.querySelector(".alert-counter").textContent = document.querySelectorAll(".alert-item").length;
    });
  });

  document.getElementById("exportButton").addEventListener("click", () => {
    const csvRows = [
      ["Product", "Category", "SKU", "Price", "Stock", "Units sold"],
      ...rows.map((row) => {
        const cells = row.querySelectorAll("td");
        const productMeta = cells[0].querySelector("small").textContent.split(" · ");
        return [
          row.dataset.name,
          productMeta[0],
          productMeta[1].replace("SKU ", ""),
          cells[1].textContent.replace("$", ""),
          cells[2].textContent.trim(),
          cells[3].textContent.trim()
        ];
      })
    ];
    const csv = csvRows
      .map((row) => row.map((value) => `"${String(value).replace(/"/g, '""')}"`).join(","))
      .join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "retail360-inventory.csv";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  document.getElementById("viewInventoryButton").addEventListener("click", () => {
    stockFilter = "all";
    document.querySelectorAll(".tab-button").forEach((button) => button.classList.toggle("active", button.dataset.filter === "all"));
    filterInventory();
    document.getElementById("inventory").scrollIntoView({ behavior: "smooth", block: "center" });
  });

  const dateRanges = ["Last 7 days", "Last 30 days", "This year"];
  document.getElementById("dateRangeButton").addEventListener("click", (event) => {
    const button = event.currentTarget;
    const currentLabel = button.textContent.replace(/[▦⌄]/g, "").trim();
    const nextIndex = (dateRanges.indexOf(currentLabel) + 1) % dateRanges.length;
    button.innerHTML = `<span>▦</span> ${dateRanges[nextIndex]} <span class="chevron">⌄</span>`;
  });
  document.getElementById("salesPeriodButton").addEventListener("click", (event) => {
    const button = event.currentTarget;
    button.innerHTML = button.textContent.includes("Monthly") ? "Weekly <span>⌄</span>" : "Monthly <span>⌄</span>";
  });
  document.getElementById("allAlertsButton").addEventListener("click", () => {
    document.getElementById("alerts").scrollIntoView({ behavior: "smooth", block: "center" });
  });
  document.getElementById("helpButton").addEventListener("click", () => {
    window.alert("Retail360 Help Center\nOur support team is ready to help.");
  });
  document.getElementById("profileButton").addEventListener("click", () => {
    window.alert("Signed in as Jordan Davis · Store Admin");
  });

  updateCart();
});
