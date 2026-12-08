# Local-only tested recommendation example

This file contains Yelp-derived identifiers and records. Keep it local pending the
permission review described in `PROTOTYPE_GUIDE.md`.

Run from the repository root in PowerShell:

```powershell
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.recommend --raw 'D:/Code - VScode/INDENG242/archive' --user 'DmfT2HBhi7iJS2zjuP7LHw' --as-of '2021-01-01 00:00:00' --latitude 39.9526 --longitude -75.1652 --k 5 --radius 3 --max-price 2 --penalty 0.02
```

Verified on 2026-12-07 with the frozen selected checkpoint. The elapsed `seconds`
field varies by run; the deterministic output was:

```text
{
  "archival": true,
  "origin": "user_supplied",
  "availability": "unknown; snapshot status only",
  "probability": "positive rating conditional on an observed review; not visitation",
  "policy": {
    "status": "optimal_sort",
    "requested": 5,
    "returned": 5,
    "shortlist": false,
    "gap": 0.0,
    "seconds": "runtime dependent",
    "category_families": 2,
    "mean_probability": 0.8044837236404419,
    "mean_distance_km": 0.8119079384433174,
    "mean_balanced_utility": 0.7882455648715756
  }
}

Christie's Deli
  categories: Restaurants, Breakfast & Brunch, Delis, Sandwiches
  price=1, probability=0.868744, distance_km=1.218178,
  historical_stars=4.819148, utility=0.844380

Reading Terminal Market
  categories: Candy Stores, Shopping, Department Stores, Fast Food, Beer, Wine & Spirits, Fruits & Veggies, Chinese, Food, Ice Cream & Frozen Yogurt, Desserts, Seafood, Health Markets, Bagels, Cheese Shops, Shopping Centers, Chocolatiers & Shops, Meat Shops, Public Markets, Food Court, Wineries, Local Flavor, Ethnic Food, Restaurants, Specialty Food, Arts & Entertainment, Juice Bars & Smoothies, Seafood Markets, Farmers Market, Coffee & Tea, Bakeries, Food Stands, Dinner Theater, Sporting Goods, Grocery, Fashion
  price=2, probability=0.786621, distance_km=0.547130,
  historical_stars=4.593788, utility=0.775678

J'aime French Bakery
  categories: Food, Juice Bars & Smoothies, Coffee & Tea, Restaurants, Bakeries, Cafes
  price=2, probability=0.787753, distance_km=0.626560,
  historical_stars=4.610674, utility=0.775222

Octopus Falafel Truck
  categories: Food Trucks, Falafel, Food Stands, Food, Mediterranean, Restaurants, Middle Eastern
  price=1, probability=0.787445, distance_km=0.690828,
  historical_stars=4.646434, utility=0.773628

Mom Mom's Kitchen and Polish Food Cart
  categories: Food, Polish, Food Trucks, Street Vendors, Restaurants
  price=1, probability=0.791856, distance_km=0.976843,
  historical_stars=4.641488, utility=0.772319
```
