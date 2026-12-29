# Failure analysis: f2_strong_full_scst

5000 images, 3760 distinct captions, 9.62 words on average. 2202 captions got no label.

Labels are word-list rules, so treat the shares as approximate. One caption can have several.

| Label | Meaning | Images | Share |
|---|---|---|---|
| missed_subject | Leaves out a word that at least 3 references use | 2629 | 52.6% |
| repeats | Says the same main word twice | 262 | 5.2% |
| wrong_count | Gives a number that no reference gives, while they give another | 60 | 1.2% |
| wrong_colour | Names a colour that no reference names, while they name another | 37 | 0.7% |
| nothing_shared | No main word in common with any reference | 31 | 0.6% |
| cut_off | Ends in the middle of a phrase | 0 | 0.0% |

## Lowest CIDEr

- **245818** (CIDEr 0.00): a group of people standing next to a truck
    - ref: a man in a uniform checking out the wreckage of a bus crash
    - ref: a public transportation bus turned over on its side
    - ref: A bus on one of it's sides after some accident.
- **52790** (CIDEr 0.00): a person riding on a bus in the woods
    - ref: A side view of a train passing through a mountain trail.
    - ref: a close up of a train on a train track near plant life
    - ref: A trolly takes tourists through a green park.
- **32391** (CIDEr 0.00): a building with graffiti on the side of a street
    - ref: A sign sitting above a store front entrance.
    - ref: a small asian surfshop below someones living space
    - ref: a Japanese store with a decorative surfboard and Japanese sign with palm trees and tropical flowers
- **163601** (CIDEr 0.00): a clock on the side of a pole
    - ref: A trio of clocks are attached to the semi-circular frame by wires.
    - ref: An arched wire sign sculpture has three clocks.
    - ref: An art sculpture with three street clocks combined together under and arch and held together in the air.
- **115793** (CIDEr 0.00): two pizzas sitting on top of a wooden table
    - ref: a person taking a bite of a personal pizza pie covered with pineapples and ham
    - ref: A pizza pie with a bite on a fork.
    - ref: A person eating from a pizza with a fork.
- **264191** (CIDEr 0.00): a bathroom with a sink and a wall
    - ref: Some rocks are collected in a corner in this room
    - ref: There are artifacts such as rocks and ceramics.
    - ref: Perhaps this could be part of an archaeological dig.
- **477172** (CIDEr 0.00): a man flying through the air while riding skis
    - ref: Skier jumping moguls on his run down the mountain.
    - ref: A person skiing on the snow in a ski race.
    - ref: The skier spreads her legs and jumps a small hill.
- **523883** (CIDEr 0.00): a banana and a knife sitting next to a table
    - ref: A squash sits on top of three bananas to form a claw.
    - ref: there are three bananas with another fruit on top of it on the counter
    - ref: A butternut squash on top of three bananas on a counter top.
- **21919** (CIDEr 0.00): a young boy is playing with a baseball bat in the grass
    - ref: A man wearing a helmet suspended from the air by ropes.
    - ref: A man in a harness lifted off of the ground suspend by an unidentifiable flying apparatus
    - ref: A man wearing a helmet airborne, strapped into a hang glide.
- **34869** (CIDEr 0.01): a donut with a sign on top of a table
    - ref: A pack of "Hiragishi Donuts" in a plastic container wrapped in a rubber band.
    - ref: Fancy doughnuts in a plastic take out container.
    - ref: A container of two Hiragishi Donuts in a plastic bag.
- **545363** (CIDEr 0.01): a couple of benches sitting next to a body of water
    - ref: There is a black and white photo with a bench falling over.
    - ref: A bench falls into a crack in the asphalt.
    - ref: A large crack in the ground that a bench has fallen into.
- **390241** (CIDEr 0.01): a white truck parked in the dirt at night
    - ref: A white train car lays on its side in the dark while a man with a light is nearby.
    - ref: on overturned bus on the side of the road
    - ref: A bus is tipped over on its side.

## Examples: nothing_shared

- **245818** (CIDEr 0.00): a group of people standing next to a truck
    - ref: a man in a uniform checking out the wreckage of a bus crash
    - ref: a public transportation bus turned over on its side
    - ref: A bus on one of it's sides after some accident.
- **52790** (CIDEr 0.00): a person riding on a bus in the woods
    - ref: A side view of a train passing through a mountain trail.
    - ref: a close up of a train on a train track near plant life
    - ref: A trolly takes tourists through a green park.
- **32391** (CIDEr 0.00): a building with graffiti on the side of a street
    - ref: A sign sitting above a store front entrance.
    - ref: a small asian surfshop below someones living space
    - ref: a Japanese store with a decorative surfboard and Japanese sign with palm trees and tropical flowers

## Examples: missed_subject

- **245818** (CIDEr 0.00): a group of people standing next to a truck
    - ref: a man in a uniform checking out the wreckage of a bus crash
    - ref: a public transportation bus turned over on its side
    - ref: A bus on one of it's sides after some accident.
- **52790** (CIDEr 0.00): a person riding on a bus in the woods
    - ref: A side view of a train passing through a mountain trail.
    - ref: a close up of a train on a train track near plant life
    - ref: A trolly takes tourists through a green park.
- **32391** (CIDEr 0.00): a building with graffiti on the side of a street
    - ref: A sign sitting above a store front entrance.
    - ref: a small asian surfshop below someones living space
    - ref: a Japanese store with a decorative surfboard and Japanese sign with palm trees and tropical flowers

## Examples: wrong_colour

- **574703** (CIDEr 0.22): a white boat is in the water with a mountain
    - ref: Mississippi paddle boats still make their way on the river.
    - ref: a big boat with a black steam stack on the latke
    - ref: A steamboat travels along a river with large green hills on the side.
- **81054** (CIDEr 0.27): a dog sitting on the hood of a white truck
    - ref: A truck parked on the side of a road next to another truck.
    - ref: A view of two trucks, one with a man in the reflection of the window.
    - ref: A beige SUV parked outside on the curb.
- **135748** (CIDEr 0.30): a small dog sitting on the floor next to an orange juice
    - ref: A tiny dog in a doggy bed covered with a blanket.
    - ref: A little foxy dog is laying in a bed covered by a crocheted blanket and sticking his tongue out.
    - ref: A small brown dog laying in a dog bed under a blanket.

## Examples: wrong_count

- **217521** (CIDEr 0.02): a couple of cats sitting next to a table
    - ref: A cat walking past a wooden desk next to another cat.
    - ref: There is a gray cat coming around the corner.
    - ref: A black cat is looking up from the floor while another black cat is looking down from a counter.
- **213809** (CIDEr 0.10): a group of pictures of two pizzas on a plate
    - ref: There are different types of Italian food in the picture.
    - ref: Four pictures of Italian foods, pizza, lasagna, an appetizer and a cheesy looking dip.
    - ref: four photos of different dishes of italian food
- **233362** (CIDEr 0.13): a couple of boats are in the water
    - ref: Artwork of a ship with three masts and one sail open with a scull and crossbones on it, in bluish gray water with gray cement wall in background.
    - ref: a little model boat speeding across the water
    - ref: A small toy ship floats across a clear stream.

## Examples: repeats

- **226170** (CIDEr 0.01): a bunch of vegetables and vegetables on a table
    - ref: a close up of a plate of food like peas and broccoli
    - ref: Peas, carrots and broccoli sit together next to a bottle of water.
    - ref: A dish made of carrots, peas, and broccoli.
- **402903** (CIDEr 0.01): a view of the back of a car with a person in a car
    - ref: A reflection on the exterior window of a vehicle.
    - ref: a parked vehicle with a glass rolled up window
    - ref: An empty truck with white doors and a yellow body.
- **456566** (CIDEr 0.05): a man eating a bowl of food in front of a bowl
    - ref: A man with an earring is drinking from a cup.
    - ref: A person who is taking a sip from a coffee cup.
    - ref: Guy in suit with ear gauges sips from a tea cup.

## Highest CIDEr

- **13597** (CIDEr 5.60): a piece of chocolate cake on a plate
    - ref: A piece of chocolate cake on a plate.
    - ref: a yellow and white plate with a piece of chocolate cake
    - ref: a piece of a chocolate cake on a plate
- **297604** (CIDEr 5.29): a man standing on top of an elephant in a river
    - ref: A man is on top of an elephant in a river.
    - ref: A person rides an elephant that is in a river.
    - ref: A person standing on the back of an elephant in a river.
- **275015** (CIDEr 5.26): a person flying a kite in a field
    - ref: a man is flying a kite in a field
    - ref: A man is flying a kite outside in a field
    - ref: A person flying a kite in the grass, during the day.
- **538513** (CIDEr 5.17): a slice of pizza on a paper plate
    - ref: A slice of pizza on a paper plate.
    - ref: A slice of pizza being served on a plate.
    - ref: A slice of pizza sits on the paper plate
- **315976** (CIDEr 5.10): a red double decker bus driving down a street
    - ref: a red double decker bus is seen coming up the street
    - ref: A red double bus is traveling down the road.
    - ref: A double decker bus is on a street.
- **413043** (CIDEr 4.85): a man riding a skateboard down a street
    - ref: A young man riding a skateboard down a street.
    - ref: A man riding a skateboard down a road.
    - ref: A man skateboards down a steep incline on an area painted with graffiti.
