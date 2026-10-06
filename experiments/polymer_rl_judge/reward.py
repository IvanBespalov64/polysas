"""Explicit utility mapping: higher utility means greater synthetic plausibility."""
KEYS = [f'question_{i}' for i in range(1, 6)]
WEIGHTS = (.20, .35, .20, .25)
MAPS = ({1:1., 2:2/3, 3:1/3, 4:0., 5:0.},
        {1:1., 2:2/3, 3:1/3, 4:0., 5:0.},
        {1:1., 2:.75, 3:.5, 4:.25, 5:0., 6:0.},
        {1:1., 2:2/3, 3:1/3, 4:0., 5:0.})


def validate(prediction):
    if set(prediction) != set(KEYS):
        raise ValueError('Missing/extra question')
    for key, maximum in zip(KEYS, [5,5,6,5,10]):
        if type(prediction[key]) is not int or not 1 <= prediction[key] <= maximum:
            raise ValueError('Invalid category')
    return prediction


def utilities(prediction):
    validate(prediction)
    return [mapping[prediction[key]] for key, mapping in zip(KEYS[:4], MAPS)]


def aggregate(prediction, profile):
    values = utilities(prediction)
    if profile in ['q1','q2','q3','q4']:return values[int(profile[1])-1]
    if profile == 'mean':return sum(values)/4
    if profile == 'sum':return sum(values)
    if profile == 'weighted':return sum(w*v for w,v in zip(WEIGHTS,values))
    raise ValueError('Unknown reward profile')


def feasible(prediction):
    return (prediction['question_1'] <= 2 and prediction['question_2'] <= 2
            and prediction['question_3'] <= 3 and prediction['question_4'] <= 2
            and prediction['question_5'] == 1)
