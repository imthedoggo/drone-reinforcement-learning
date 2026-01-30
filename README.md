

## What a successful game looks like (5*5 board)

Initial observation: [0 0 1 0 0]
Initial info: 
```
{'drone_pos': array([0, 0]), 'target_pos': array([1, 0]), 'has_target': False, 'steps': 0, 'distance_to_target': np.float64(1.0), 'distance_to_base': np.float64(0.0)}
```

Step: 0/200
Has target: False
```aiignore
. . . . .
. . . . .
. . . . .
. . . . .
D T . . .
```


Action: 4, Reward: 1

Step: 1/200
Has target: True
```aiignore
. . . . .
. . . . .
. . . . .
. . . . .
B D . . .
```

Action: 0, Reward: 0

Step: 2/200
Has target: True
```aiignore
. . . . .
. . . . .
. . . . .
. . . . .
B D . . .
```

Action: 3, Reward: 10

Step: 3/200
Has target: True
```aiignore
. . . . .
. . . . .
. . . . .
. . . . .
D . . . .
```

Episode finished!
