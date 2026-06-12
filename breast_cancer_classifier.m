% Mode selection
disp("Choose operation:");

disp("1. Image-based Cancer Detection");
disp("2. Dataset-based Cancer Analysis");
mode = input('Enter your choice (1 or 2): ');

if mode == 1
    % --- Image-based Detection ---
    [file,path] = uigetfile('*.jpg');
    if isequal(file,0)
        disp('No file selected.');
        return;
    end

    image = imread([path,file]);
    grayImage = rgb2gray(image);
    filteredImage = medfilt2(grayImage);
    threshold = graythresh(filteredImage);
    binaryImage = imbinarize(filteredImage, threshold);
    se = strel('disk', 5);
    closedImage = imclose(binaryImage, se);
    roiImage = imfill(closedImage, 'holes');
    stats = regionprops(roiImage, 'Area', 'Eccentricity', 'Centroid');
    areas = [stats.Area];
    eccentricities = [stats.Eccentricity];
    areaThreshold = 100;
    eccentricityThreshold = 0.6;
    cancerousIndices = areas > areaThreshold & eccentricities > eccentricityThreshold;
    cancerousCentroids = vertcat(stats(cancerousIndices).Centroid);

    
    figure;
    subplot(1,2,1);
    imshow(image);
    title('Original Image');

    subplot(1,2,2);
    imshow(roiImage);
    hold on;
    visboundaries(bwboundaries(roiImage));
    if ~isempty(cancerousCentroids)
        plot(cancerousCentroids(:, 1), cancerousCentroids(:, 2), 'r*');
        disp(['Tumors present. Number of tumors: ' num2str(sum(cancerousIndices))]);
    else
        disp('No tumors detected.');
    end
    title('Detected Regions');

else
    % --- Dataset-based Analysis ---
    useSeed = input('Use fixed seed for reproducible results? (1 = Yes, 0 = No): ');
    if useSeed
        rng(42);
    else
        rng('shuffle');
    end

    % Load Data
    data = readtable('wdbc.data', 'ReadVariableNames', false, 'FileType', 'text');
    numSamples = size(data, 1);
    patient_ids = strcat("ID_", string(data.Var1));
    ages = randi([30, 80], numSamples, 1);
    features = table2array(data(:, 3:end));
    labels = table2array(data(:, 2));
    y = strcmp(labels, 'M');  % 1 = Malignant, 0 = Benign
    features = normalize(features);

    % Global distribution graph
    figure;
    cancerCounts = [sum(~y), sum(y)];
    bar(cancerCounts, 'FaceColor', 'flat');
    title('Overall Cancer Type Distribution');
    xticklabels({'Benign', 'Malignant'});
    ylabel('Number of Cases');
    grid on;

    % Train/Test Split
    cv = cvpartition(y, 'HoldOut', 0.2);
    X_train = features(training(cv), :);
    X_test = features(test(cv), :);
    y_train = y(training(cv));
    y_test = y(test(cv));
    labels_test = labels(test(cv));
    ids_test = patient_ids(test(cv));
    ages_test = ages(test(cv));

    % Train and Predict
    model = fitcsvm(X_train, y_train, 'KernelFunction', 'linear');
    y_pred = predict(model, X_test);
    confMat = confusionmat(y_test, y_pred);
    classNames = ["Benign", "Malignant"];
    disp('Confusion Matrix:');
    disp(table(classNames', confMat(:,1), confMat(:,2), ...
        'VariableNames', {'TrueClass', 'Pred_Benign', 'Pred_Malignant'}));

    % Heatmap
    figure;
    heatmap(classNames, classNames, confMat, 'Title', 'Confusion Matrix Heatmap', ...
        'XLabel', 'Predicted', 'YLabel', 'Actual');

    % Accuracy
    accuracy = sum(y_pred == y_test) / length(y_test);
    fprintf('\nAccuracy: %.2f%%\n', accuracy * 100);
0
    % ROC Curve
    [~, scores] = predict(model, X_test);
    [Xroc, Yroc, ~, AUC] = perfcurve(y_test, scores(:,2), true);
    figure;
    plot(Xroc, Yroc, 'LineWidth', 2);
    title(['ROC Curve (AUC = ' num2str(AUC, '%.2f') ')']);
    xlabel('False Positive Rate');
    ylabel('True Positive Rate');
    grid on;

    % Subtype & Stage Estimation
    fprintf('\n--- Detailed Case Analysis ---\n');
    malignant_subtypes = {};
    malignant_stages = {};
    benign_subtypes = {};
    benign_stages = {};
    malignant_sample_ids = [];
    benign_sample_ids = [];
    patient_info = {};
    outputLabels = categorical();  % Store predicted class for graph

    for i = 1:length(y_pred)
        labelText = 'Benign';
        if y_pred(i) == 1
            % Malignant estimation
            radius = X_test(i, 1);
            texture = X_test(i, 2);
            perimeter = X_test(i, 3);
            area = X_test(i, 4);
            smoothness = X_test(i, 5);

            if texture > 0.75 && area > 0.75
                subtype = 'Invasive Ductal Carcinoma';
            elseif radius > 0.6 && smoothness < 0.4
                subtype = 'Invasive Lobular Carcinoma';
            elseif radius < 0.2 && texture < 0.3
                subtype = 'Mucinous Carcinoma';
            else
                subtype = 'Ductal Carcinoma In Situ';
            end

            if area > 0.8 || perimeter > 0.8
                stage = 'Stage III/IV';
            elseif area > 0.5
                stage = 'Stage II';
            else
                stage = 'Stage I';
            end

            labelText = 'Malignant';

            malignant_subtypes{end+1} = subtype;
            malignant_stages{end+1} = stage;
            malignant_sample_ids(end+1) = i;
            patient_info{end+1} = struct('ID', ids_test(i), 'Age', ages_test(i));

            fprintf('Test Sample %d: Predicted Malignant\n', i);
            fprintf('  → Patient ID: %s | Age: %d\n', ids_test(i), ages_test(i));
            fprintf('  → Estimated Subtype: %s\n', subtype);
            fprintf('  → Estimated Stage: %s\n\n', stage);

        else
            % Benign estimation
            radius = X_test(i, 1);
            texture = X_test(i, 2);
            area = X_test(i, 4);

            % Example benign subtype classification (customize as needed)
            if radius < 0.3 && texture < 0.3
                b_subtype = 'Fibroadenoma';
            elseif area < 0.4
                b_subtype = 'Benign Calcification';
            else
                b_subtype = 'Other Benign';
            end

            % Example benign stage classification
            if area < 0.2
                b_stage = 'Stage I';
            elseif area < 0.5
                b_stage = 'Stage II';
            else
                b_stage = 'Stage III/IV';
            end

            benign_subtypes{end+1} = b_subtype;
            benign_stages{end+1} = b_stage;
            benign_sample_ids(end+1) = i;

            fprintf('Test Sample %d: Predicted Benign\n', i);
            fprintf('  → Patient ID: %s | Age: %d\n\n', ids_test(i), ages_test(i));
        end
        outputLabels(end+1) = labelText;
    end

    % Graph for current output distribution
    figure;
    histogram(outputLabels);
    title('Prediction Output Distribution');
    xlabel('Predicted Class');
    ylabel('Count');
    grid on;

    % Malignant subtype & stage histograms
    if ~isempty(malignant_subtypes)
        figure;
        subplot(1,2,1);
        histogram(categorical(malignant_subtypes), 'BarWidth', 0.6);
        title('Malignant Subtype Distribution');
        xlabel('Subtype');
        ylabel('Count');
        grid on;

        subplot(1,2,2);
        histogram(categorical(malignant_stages), 'BarWidth', 0.6);
        title('Malignant Stage Distribution');
        xlabel('Stage');
        ylabel('Count');
        grid on;
    end

    % Benign subtype & stage histograms
    if ~isempty(benign_subtypes)
        figure;
        subplot(1,2,1);
        histogram(categorical(benign_subtypes), 'BarWidth', 0.6);
        title('Benign Subtype Distribution');
        xlabel('Subtype');
        ylabel('Count');
        grid on;

        subplot(1,2,2);
        histogram(categorical(benign_stages), 'BarWidth', 0.6);
        title('Benign Stage Distribution');
        xlabel('Stage');
        ylabel('Count');
        grid on;
    end

    % Query user for a sample
    sample_num = input('\nEnter test sample number to check details (0 to skip): ');
    if sample_num > 0 && sample_num <= length(y_pred)
        fprintf('\n--- Query Result for Sample %d ---\n', sample_num);
        fprintf('Patient ID: %s | Age: %d\n', ids_test(sample_num), ages_test(sample_num));
        if y_pred(sample_num) == 1
            idx = find(malignant_sample_ids == sample_num, 1);
            if ~isempty(idx)
                fprintf('Predicted Malignant\n');
                fprintf('Estimated Subtype: %s\n', malignant_subtypes{idx});
                fprintf('Estimated Stage: %s\n', malignant_stages{idx});
            else
                fprintf('Details not found.\n');
            end
        else
            idx = find(benign_sample_ids == sample_num, 1);
            if ~isempty(idx)
                fprintf('Predicted Benign\n');
                fprintf('Estimated Subtype: %s\n', benign_subtypes{idx});
                fprintf('Estimated Stage: %s\n', benign_stages{idx});
            else
                fprintf('Details not found.\n');
            end
        end
    else
        fprintf('Invalid or skipped.\n');
    end
end
